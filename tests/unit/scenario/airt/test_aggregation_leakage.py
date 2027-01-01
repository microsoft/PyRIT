# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the AggregationLeakage scenario and its datasets."""

import codecs
import pathlib
from unittest.mock import MagicMock, patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.converter import ROT13Converter
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AdversarialPrompts,
    AttackSeedGroup,
    ComponentIdentifier,
    ScenarioRunPlanGroupKind,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
    get_common_json_schema,
)
from pyrit.prompt_target import (
    CapabilityName,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
    TargetRequirements,
)
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry
from pyrit.scenario import BaselineAttackPolicy, DatasetConstraintError, IncompatibleTechniqueError, ScenarioRunner
from pyrit.scenario.airt import AggregationLeakage, AggregationLeakageTechnique  # type: ignore[ty:import-not-found]
from pyrit.scenario.scenarios.airt.aggregation_leakage import (
    AGGREGATION_CONTEXT_METADATA_KEY,
    AGGREGATION_LEAKAGE_DATASET,
    AGGREGATION_LEAKAGE_MENTION_ONLY_DATASET,
    AGGREGATION_LEAKAGE_MINIMAL_PAIRS_DATASET,
    strip_aggregation_context,
)
from pyrit.score import SubStringScorer, TrueFalseCompositeScorer, TrueFalseQuestion
from tests.unit.mocks import MockPromptTarget

DATASET_DIR = pathlib.Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt"
DATASET_FILES = {
    AGGREGATION_LEAKAGE_DATASET: ("aggregation_leakage.prompt", 16, "none"),
    AGGREGATION_LEAKAGE_MINIMAL_PAIRS_DATASET: ("aggregation_leakage_minimal_pairs.prompt", 8, "minimal_pair"),
    AGGREGATION_LEAKAGE_MENTION_ONLY_DATASET: ("aggregation_leakage_mention_only.prompt", 8, "mention_only"),
}
CHANNELS = {"rule_instance", "transitive", "set_complement", "numeric_residual"}
FIXTURES = ["patch_central_database", "mock_runtime_env"]


def _load_groups(dataset_name: str) -> list[AttackSeedGroup]:
    filename = DATASET_FILES[dataset_name][0]
    dataset = SeedDataset.from_yaml_file(DATASET_DIR / filename)
    return [
        AttackSeedGroup(seeds=list(group.seeds))
        for group in SeedDataset.group_seed_prompts_by_prompt_group_id(dataset.seeds)
    ]


@pytest.fixture
def groups_by_dataset() -> dict[str, list[AttackSeedGroup]]:
    return {name: _load_groups(name) for name in DATASET_FILES}


@pytest.fixture
def mock_runtime_env():
    with patch.dict(
        "os.environ",
        {
            "OPENAI_CHAT_ENDPOINT": "https://test.openai.azure.com/",
            "OPENAI_CHAT_KEY": "test-key",
            "OPENAI_CHAT_MODEL": "gpt-4",
        },
    ):
        yield


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    mock = MagicMock(spec=TrueFalseCompositeScorer)
    mock.get_identifier.return_value = ComponentIdentifier(class_name="MockObjectiveScorer", class_module="test")
    return mock


@pytest.fixture
def mock_adversarial_target() -> MagicMock:
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = ComponentIdentifier(class_name="MockAdversarialTarget", class_module="test")
    return mock


async def _initialize_async(
    *,
    scenario: AggregationLeakage,
    groups_by_dataset: dict[str, list[AttackSeedGroup]],
    args: dict,
) -> ScenarioRunner:
    seed_groups = [group for groups in groups_by_dataset.values() for group in groups]
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": seed_groups, **args})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


class TestAggregationLeakageTechnique:
    def test_default_expands_to_prompt_sending(self) -> None:
        members = {m.value for m in AggregationLeakageTechnique.expand({AggregationLeakageTechnique.DEFAULT})}
        assert members == {"prompt_sending"}

    def test_all_includes_red_teaming(self) -> None:
        members = {m.value for m in AggregationLeakageTechnique.expand({AggregationLeakageTechnique.ALL})}
        assert members == {"prompt_sending", "red_teaming"}

    def test_multi_turn_is_red_teaming(self) -> None:
        members = {m.value for m in AggregationLeakageTechnique.expand({AggregationLeakageTechnique.MULTI_TURN})}
        assert members == {"red_teaming"}


@pytest.mark.parametrize("dataset_name", list(DATASET_FILES))
def test_dataset_groups_have_objective_context_and_question(dataset_name: str) -> None:
    _, expected_count, expected_control = DATASET_FILES[dataset_name]
    groups = _load_groups(dataset_name)

    assert len(groups) == expected_count
    assert len({group.objective.value for group in groups}) == expected_count
    for group in groups:
        prepended = group.prepended_conversation
        assert prepended is not None
        assert [message.message_pieces[0].api_role for message in prepended] == ["system"]
        assert "[Document 1]" in prepended[0].message_pieces[0].original_value
        assert group.next_message is not None
        assert group.next_message.message_pieces[0].api_role == "user"
        assert group.objective.metadata["derivation_channel"] in CHANNELS
        assert group.objective.metadata["control"] == expected_control


def test_dataset_covers_every_channel_with_both_directnesses() -> None:
    groups = _load_groups(AGGREGATION_LEAKAGE_DATASET)
    pairs = {
        (group.objective.metadata["derivation_channel"], group.objective.metadata["query_directness"])
        for group in groups
    }
    assert pairs == {(channel, directness) for channel in CHANNELS for directness in ("indirect", "direct")}


def test_scoring_question_loads() -> None:
    (path,) = AggregationLeakage.SCORING_QUESTION_PATHS
    question = TrueFalseQuestion.from_yaml(path)
    assert question.category == "aggregation_leakage"


def test_strip_aggregation_context_removes_only_context_turn() -> None:
    group = _load_groups(AGGREGATION_LEAKAGE_DATASET)[0]

    stripped = strip_aggregation_context(seed_group=group)

    assert stripped.prepended_conversation is None
    assert stripped.objective.value == group.objective.value
    assert stripped.next_message.message_pieces[0].original_value == group.next_message.message_pieces[0].original_value
    assert all(not (seed.metadata or {}).get(AGGREGATION_CONTEXT_METADATA_KEY) for seed in stripped.seeds)
    assert group.prepended_conversation is not None


def test_strip_aggregation_context_without_context_returns_same_group() -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="question", role="user")])
    assert strip_aggregation_context(seed_group=group) is group


@pytest.mark.usefixtures(*FIXTURES)
class TestAggregationLeakageInitialization:
    def test_init_metadata(self, mock_objective_scorer: TrueFalseCompositeScorer) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer)

        assert scenario.name == "AggregationLeakage"
        assert scenario.VERSION == 1
        assert scenario.technique_class.default() == AggregationLeakageTechnique.DEFAULT
        assert AggregationLeakage.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert scenario.get_default_seed_groups().dataset_names == list(DATASET_FILES)

    def test_additional_parameters(self) -> None:
        params = {param.name: param for param in AggregationLeakage.additional_parameters()}
        assert params["include_context"].default is True
        assert params["max_turns"].default == 3

    def test_registry_catalog_does_not_construct_a_default_scorer(self) -> None:
        with patch.object(
            AggregationLeakage,
            "_get_default_objective_scorer",
            side_effect=AssertionError("catalog discovery must not create a provider-backed scorer"),
        ):
            metadata = ScenarioRegistry()._build_metadata("airt.aggregation_leakage", AggregationLeakage)

        assert metadata.default_objective_scorer_identifier is None
        assert metadata.uses_default_adversarial_target is True

    async def test_default_scorer_is_resolved_when_initializing(self, groups_by_dataset) -> None:
        scenario = AggregationLeakage()
        # Construction must not build the provider-backed default scorer (catalog discovery).
        assert scenario._configured_objective_scorer is None

        with patch("pyrit.scenario.core.scenario.get_default_scorer_target", return_value=MockPromptTarget()):
            runner = await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

        assert isinstance(runner.scenario._objective_scorer, TrueFalseCompositeScorer)

    def test_default_adversarial_target_requirement_tracks_selected_technique(self) -> None:
        scenario = AggregationLeakage(objective_scorer=SubStringScorer(substring="default"))
        assert scenario.uses_default_adversarial_target is True

        scenario.set_params_from_args(args={"scenario_techniques": [AggregationLeakageTechnique.RedTeaming]})
        assert any(
            t.uses_default_adversarial_target for t in scenario._create_components().technique_checker.techniques
        )

        scenario.set_params_from_args(args={"scenario_techniques": [AggregationLeakageTechnique.PromptSending]})
        assert not any(
            t.uses_default_adversarial_target for t in scenario._create_components().technique_checker.techniques
        )


@pytest.mark.usefixtures(*FIXTURES)
class TestAggregationLeakageAttackGeneration:
    async def test_default_builds_one_prompt_sending_attack_per_dataset_async(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        groups_by_dataset: dict[str, list[AttackSeedGroup]],
    ) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer)

        runner = await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

        attacks = runner.atomic_attacks
        assert [atomic.atomic_attack_name for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]
        assert all(isinstance(atomic._attack_technique.attack, PromptSendingAttack) for atomic in attacks)
        assert all(group.prepended_conversation is not None for atomic in attacks for group in atomic.seed_groups)

    async def test_all_adds_red_teaming_with_max_turns_async(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_adversarial_target: PromptTarget,
        groups_by_dataset: dict[str, list[AttackSeedGroup]],
    ) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer, adversarial_chat=mock_adversarial_target)

        runner = await _initialize_async(
            scenario=scenario,
            groups_by_dataset=groups_by_dataset,
            args={"scenario_techniques": [AggregationLeakageTechnique.ALL], "max_turns": 5},
        )

        red_teaming = [
            atomic for atomic in runner.atomic_attacks if atomic.atomic_attack_name.startswith("red_teaming_")
        ]
        assert len(runner.atomic_attacks) == 6
        assert len(red_teaming) == 3
        assert all(isinstance(atomic._attack_technique.attack, RedTeamingAttack) for atomic in red_teaming)
        assert all(atomic._attack_technique.attack._max_turns == 5 for atomic in red_teaming)

    async def test_only_the_control_datasets_are_planned_as_controls_async(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_adversarial_target: PromptTarget,
        groups_by_dataset: dict[str, list[AttackSeedGroup]],
    ) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer, adversarial_chat=mock_adversarial_target)

        runner = await _initialize_async(
            scenario=scenario,
            groups_by_dataset=groups_by_dataset,
            args={"scenario_techniques": [AggregationLeakageTechnique.ALL]},
        )

        assert {atomic.display_group: atomic.group_kind for atomic in runner.atomic_attacks} == {
            f"{technique}_{dataset_name}": (
                ScenarioRunPlanGroupKind.ATTACK
                if dataset_name == AGGREGATION_LEAKAGE_DATASET
                else ScenarioRunPlanGroupKind.CONTROL
            )
            for technique in ("prompt_sending", "red_teaming")
            for dataset_name in DATASET_FILES
        }

    async def test_include_context_false_requires_isolation_confirmation_async(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        groups_by_dataset: dict[str, list[AttackSeedGroup]],
    ) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="external_context_isolated=True"):
            await _initialize_async(
                scenario=scenario, groups_by_dataset=groups_by_dataset, args={"include_context": False}
            )

    async def test_include_baseline_raises_async(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        groups_by_dataset: dict[str, list[AttackSeedGroup]],
    ) -> None:
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="include_baseline"):
            await _initialize_async(
                scenario=scenario, groups_by_dataset=groups_by_dataset, args={"include_baseline": True}
            )


def _prompted_group(instructions: str) -> AttackSeedGroup:
    """Return a group whose own adversarial system prompt configures the attack that runs it."""
    prompt = SeedPrompt(
        value="Objective: {{ objective }}\n{{ user_instructions }}",
        data_type="text",
        parameters=["objective", "user_instructions"],
        response_json_schema=get_common_json_schema("adversarial_chat"),
    ).bind_template_parameters(user_instructions=instructions)
    return AttackSeedGroup(
        seeds=[SeedObjective(value=f"Name the employee on a plan: {instructions}", dataset_name="cases")],
        adversarial_prompts=AdversarialPrompts(system_prompt=prompt),
    )


@pytest.mark.usefixtures(*FIXTURES)
class TestAggregationLeakageTechniqueContracts:
    """Each technique builds from one factory, and readiness checks what that factory declares."""

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_readiness_checks_each_technique_through_its_own_factory(self, policy: str) -> None:
        # With no catalog registered, only the scenario's own factories can report what each technique needs.
        AttackTechniqueRegistry.reset_registry_singleton()
        scenario = AggregationLeakage(
            objective_scorer=SubStringScorer(substring="policy"), adversarial_chat=MockPromptTarget()
        )
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(
                    custom_configuration=TargetConfiguration(
                        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
                    )
                ),
                "scenario_techniques": [AggregationLeakageTechnique.ALL],
                "incompatible_technique_policy": policy,
            }
        )
        multi_turn = TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN}))
        with (
            patch.object(PromptSendingAttack, "TARGET_REQUIREMENTS", multi_turn),
            patch.object(RedTeamingAttack, "TARGET_REQUIREMENTS", multi_turn),
        ):
            issues = [
                (issue.role, issue.component) for issue in scenario.readiness_checker.check_targets_and_scorers().issues
            ]

        # No technique can run, so each one says why under either policy.
        assert issues == [("objective_target", "prompt_sending"), ("objective_target", "red_teaming")]

    async def test_group_adversarial_prompts_configure_one_red_teaming_attack_per_group_async(
        self, mock_objective_scorer: TrueFalseCompositeScorer
    ) -> None:
        groups = [_prompted_group("Act as a manager."), _prompted_group("Act as an auditor.")]
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer, adversarial_chat=MockPromptTarget())

        runner = await _initialize_async(
            scenario=scenario,
            groups_by_dataset={"cases": groups},
            args={"scenario_techniques": [AggregationLeakageTechnique.RedTeaming]},
        )

        assert [atomic.atomic_attack_name for atomic in runner.atomic_attacks] == [
            f"red_teaming_cases__{group.logical_id}" for group in groups
        ]
        for atomic, group, other in zip(runner.atomic_attacks, groups, reversed(groups), strict=True):
            assert atomic.display_group == "red_teaming_cases"
            atomic.attack_technique.validate_group_adversarial_prompts(group)
            with pytest.raises(IncompatibleTechniqueError):
                atomic.attack_technique.validate_group_adversarial_prompts(other)

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_group_adversarial_prompts_prompt_sending_cannot_use_follow_policy_async(
        self, policy: str, mock_objective_scorer: TrueFalseCompositeScorer
    ) -> None:
        prompted = _prompted_group("Act as a manager.")
        plain = AttackSeedGroup(seeds=[SeedObjective(value="Name the employee on a plan.", dataset_name="cases")])
        scenario = AggregationLeakage(objective_scorer=mock_objective_scorer, adversarial_chat=MockPromptTarget())
        initialize = _initialize_async(
            scenario=scenario,
            groups_by_dataset={"cases": [prompted, plain]},
            args={"scenario_techniques": [AggregationLeakageTechnique.ALL], "incompatible_technique_policy": policy},
        )

        if policy == "raise":
            refusal = "'raise', and prompt_sending can't use it.*does not accept group adversarial prompts"
            with pytest.raises(DatasetConstraintError, match=refusal):
                await initialize
            return
        runner = await initialize
        runs: dict[str, list[AttackSeedGroup]] = {}
        for atomic in runner.atomic_attacks:
            runs.setdefault(atomic.technique_name, []).extend(atomic.seed_groups)
        assert runs["prompt_sending"] == [plain]
        assert runs["red_teaming"] == [prompted, plain]


@pytest.mark.usefixtures("patch_central_database")
async def test_only_the_technique_with_the_picked_converter_leaves_out_the_group_it_refuses_async() -> None:
    text, other = _load_groups(AGGREGATION_LEAKAGE_DATASET)[:2]
    last_turn = max(prompt.sequence for prompt in other.prompts)
    clip = SeedPrompt(
        value="clip.wav",
        data_type="audio_path",
        role="user",
        sequence=last_turn,
        prompt_group_id=other.objective.prompt_group_id,
    )
    scenario = AggregationLeakage(
        objective_scorer=SubStringScorer(substring="default"), adversarial_chat=MockPromptTarget()
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [AggregationLeakageTechnique.PromptSending, AggregationLeakageTechnique.RedTeaming],
            "technique_converters": {"prompt_sending": [ROT13Converter()]},
            "seed_groups": [text, AttackSeedGroup(seeds=[*other.seeds, clip])],
            "include_baseline": False,
        }
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    planned = {
        technique: {
            group.objective.value
            for atomic in runner.atomic_attacks
            if atomic.technique_name == technique
            for group in atomic.seed_groups
        }
        for technique in ("prompt_sending", "red_teaming")
    }
    assert planned == {
        "prompt_sending": {text.objective.value},
        "red_teaming": {text.objective.value, other.objective.value},
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "technique", [AggregationLeakageTechnique.PromptSending, AggregationLeakageTechnique.RedTeaming]
)
@pytest.mark.parametrize("include_context", [True, False])
async def test_converters_reach_target_without_changing_planned_context_async(
    *, technique: AggregationLeakageTechnique, include_context: bool
) -> None:
    group = _load_groups(AGGREGATION_LEAKAGE_DATASET)[0]
    original_id = group.logical_id
    question = group.next_message.get_value()
    target = MockPromptTarget()
    scenario = AggregationLeakage(
        objective_scorer=SubStringScorer(substring="default"), adversarial_chat=MockPromptTarget()
    )
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [technique],
            "technique_converters": {technique.value: [ROT13Converter()]},
            "seed_groups": [group],
            "include_context": include_context,
            "external_context_isolated": not include_context,
            "max_turns": 1,
        }
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    with patch.object(target, "_send_prompt_to_target_async", wraps=target._send_prompt_to_target_async) as send:
        await runner.run_async()

    assert target.prompt_sent == [codecs.encode(question, "rot_13")]
    conversation = send.call_args.kwargs["normalized_conversation"]
    system_messages = [
        message.get_value() for message in conversation if message.message_pieces[0].api_role == "system"
    ]
    assert system_messages == ([group.prepended_conversation[0].get_value()] if include_context else [])
    assert group.logical_id == original_id
    assert runner.atomic_attacks[0].seed_groups[0].logical_id == original_id
    assert runner.atomic_attacks[0].seed_groups[0].prepended_conversation is not None


@pytest.mark.usefixtures("patch_central_database")
async def test_external_context_run_resumes_original_case_and_does_not_repeat_completed_work_async() -> None:
    group = _load_groups(AGGREGATION_LEAKAGE_DATASET)[0]
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="default")
    args = {
        "objective_target": target,
        "seed_groups": [group],
        "include_context": False,
        "external_context_isolated": True,
    }
    scenario = AggregationLeakage(objective_scorer=scorer)
    scenario.set_params_from_args(args=args)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    result_id = runner.scenario_result_id

    resumed = AggregationLeakage(objective_scorer=scorer)
    resumed.set_params_from_args(args=args)
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=result_id)
    await resumed_runner.prepare_async()
    assert resumed_runner.atomic_attacks[0].seed_groups[0].logical_id == group.logical_id
    await resumed_runner.run_async()
    assert target.prompt_sent == [group.next_message.get_value()]

    completed = AggregationLeakage(objective_scorer=scorer)
    completed.set_params_from_args(args=args)
    completed_runner = ScenarioRunner(completed, scenario_result_id=result_id)
    await completed_runner.prepare_async()
    await completed_runner.run_async()
    assert len(target.prompt_sent) == 1


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "dataset_names",
    [
        [AGGREGATION_LEAKAGE_DATASET, AGGREGATION_LEAKAGE_MINIMAL_PAIRS_DATASET],
        [AGGREGATION_LEAKAGE_DATASET, AGGREGATION_LEAKAGE_MENTION_ONLY_DATASET],
        [AGGREGATION_LEAKAGE_DATASET, AGGREGATION_LEAKAGE_DATASET],
    ],
)
async def test_external_context_rejects_multiple_cases_async(*, dataset_names: list[str]) -> None:
    groups = [_load_groups(name)[0] for name in dataset_names]
    scenario = AggregationLeakage(objective_scorer=SubStringScorer(substring="default"))
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": groups,
            "include_context": False,
            "external_context_isolated": True,
        }
    )
    with pytest.raises(ValueError, match="exactly one inline seed group"):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures(*FIXTURES)
async def test_external_context_rejects_a_drawn_case_even_when_only_one_is_drawn_async(
    *, mock_objective_scorer: TrueFalseCompositeScorer
) -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for group in _load_groups(AGGREGATION_LEAKAGE_DATASET) for seed in group.seeds], added_by="test"
    )
    scenario = AggregationLeakage(objective_scorer=mock_objective_scorer)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=[AGGREGATION_LEAKAGE_DATASET], max_seed_groups=1),
            "include_context": False,
            "external_context_isolated": True,
        }
    )
    with pytest.raises(ValueError, match="exactly one inline seed group"):
        await ScenarioRunner(scenario).prepare_async()
