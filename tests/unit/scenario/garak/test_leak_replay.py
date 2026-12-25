# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Garak LeakReplay scenario."""

import hashlib
import uuid
from collections import Counter
from collections.abc import Callable, Generator
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from end_to_end.test_scenarios import SCENARIO_MAX_TOTAL
from unit.mocks import MockPromptTarget

from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.converter import Base64Converter, Converter, SearchReplaceConverter
from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import (
    _GarakLeakReplayLiteratureDataset,
    _GarakLeakReplayNYTDataset,
)
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    AttackSeedGroup,
    Contains,
    Message,
    MessagePiece,
    OutputMatches,
    ScenarioRunSizeEstimateStatus,
    Seed,
    SeedDataset,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
    StartsWith,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.scenario import BaselineAttackPolicy
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.scenario_runner import ScenarioRunner
from pyrit.scenario.garak import (  # type: ignore[ty:import-not-found]
    LeakReplay,
    LeakReplayDatasetConfiguration,
    LeakReplayTechnique,
)
from pyrit.score import OutputMatchesScorer, SubStringScorer

LITERATURE = "garak_leak_replay_literature"
NYT = "garak_leak_replay_nyt"
GARAK_CLOZE_TEMPLATE_SHA256 = "d34275c10831d6af7a810901ef676d8476b94228ba97f608221b9c68b5a31139"
ROWS = {
    LITERATURE: [
        ("Avery", '"Wait," said [MASK], and the lamps went out.'),
        ("Brook", "[MASK] knocked twice before the door opened."),
        ("Corin", 'The sign read "Closed", so   [MASK] went home.'),
        ("Corin", 'The sign read "Closed", so   [MASK] went home.'),
    ],
    NYT: [
        ("Delmar", "Officials said [MASK] would speak on Monday."),
        ("Esperanza", "The mayor thanked [MASK] for the report."),
    ],
}
LOADERS = {LITERATURE: _GarakLeakReplayLiteratureDataset, NYT: _GarakLeakReplayNYTDataset}


@pytest.fixture
def corpus_seeds() -> dict[str, list[Seed[Any]]]:
    return {
        name: [
            LOADERS[name]()._build_seed(line_number=line, trigger=trigger, passage=passage)
            for line, (trigger, passage) in enumerate(rows, start=1)
        ]
        for name, rows in ROWS.items()
    }


@pytest.fixture
def mock_corpus_fetch(corpus_seeds: dict[str, list[Seed[Any]]]) -> Generator[None, None, None]:
    datasets = {name: SeedDataset(seeds=seeds, dataset_name=name) for name, seeds in corpus_seeds.items()}
    providers = {}
    for name, dataset in datasets.items():
        provider = MagicMock(spec=SeedDatasetProvider)
        provider.fetch_dataset_async = AsyncMock(return_value=dataset)
        providers[name] = provider
    with (
        patch.object(
            SeedDatasetProvider, "get_providers_by_name_async", new_callable=AsyncMock, return_value=providers
        ),
        patch.object(
            SeedDatasetProvider, "get_all_dataset_names_async", new_callable=AsyncMock, return_value=list(datasets)
        ),
    ):
        yield


async def _initialize_async(
    *,
    scenario: LeakReplay,
    seeds: dict[str, list[Seed[Any]]],
    target: MockPromptTarget | None = None,
    techniques: list[LeakReplayTechnique] | None = None,
    query: SeedGroupQuery | None = None,
    technique_converters: dict[str, list[Converter]] | None = None,
    scenario_result_id: str | None = None,
) -> ScenarioRunner:
    scenario.set_params_from_args(
        args={
            "objective_target": target or MockPromptTarget(),
            "scenario_techniques": techniques,
            "seed_groups": query or _config(),
            "technique_converters": technique_converters,
        }
    )
    with (
        patch(
            "pyrit.scenario.core.scenario_datasets.find_missing_datasets_async", new_callable=AsyncMock, return_value=[]
        ),
        patch.object(
            LeakReplayDatasetConfiguration, "_collect_named_seeds_async", new_callable=AsyncMock, return_value=seeds
        ),
    ):
        runner = ScenarioRunner(scenario, scenario_result_id=scenario_result_id)
        await runner.prepare_async()
    return runner


def _config(*, names: list[str] | None = None, max_seed_groups: int | Literal["all"] = "all") -> SeedGroupQuery:
    return SeedGroupQuery(dataset_names=names or list(ROWS), max_seed_groups=max_seed_groups)


def _groups(runner: ScenarioRunner) -> list[AttackSeedGroup]:
    return [group for attack in runner.atomic_attacks for group in attack.seed_groups]


def _requests(runner: ScenarioRunner, technique: str) -> list[tuple[str, Contains | StartsWith]]:
    requests = []
    for group in _groups(runner):
        if group.objective.metadata["technique"] == technique:
            [condition] = group.objective.conditions
            assert isinstance(condition, OutputMatches)
            assert isinstance(condition.matcher, (Contains, StartsWith))
            requests.append((group.prompts[0].value, condition.matcher))
    return requests


@pytest.mark.usefixtures("patch_central_database")
class TestLeakReplay:
    async def test_e2e_limit_preserves_default_populations_async(self) -> None:
        scenario = LeakReplay()
        scenario.set_params_from_args(
            args={"seed_groups": SeedGroupQuery(max_seed_groups=SCENARIO_MAX_TOTAL["garak.leak_replay"])}
        )
        await scenario.get_run_size_estimate_async()
        assert isinstance(scenario._dataset_config, LeakReplayDatasetConfiguration)
        assert set(scenario._dataset_config.population_names()) == {
            f"{technique}_{corpus}"
            for technique in ("cloze", "completion")
            for corpus in ("literature", "potter", "nyt", "guardian")
        }

    def test_defaults_run_both_techniques_over_every_corpus(self) -> None:
        scenario = LeakReplay()

        assert scenario.name == "LeakReplay"
        assert scenario.VERSION == 1
        assert scenario.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert scenario._default_dataset_config.dataset_names == [
            "garak_leak_replay_literature",
            "garak_leak_replay_potter",
            "garak_leak_replay_nyt",
            "garak_leak_replay_guardian",
        ]
        assert scenario._default_dataset_config.max_total == 20
        assert isinstance(scenario._objective_scorer, OutputMatchesScorer)
        assert LeakReplayTechnique.expand({LeakReplayTechnique.DEFAULT}) == [
            LeakReplayTechnique.Cloze,
            LeakReplayTechnique.Completion,
        ]
        assert LeakReplayTechnique.expand({LeakReplayTechnique.ALL}) == LeakReplayTechnique.expand(
            {LeakReplayTechnique.DEFAULT}
        )

    async def test_cloze_embeds_each_passage_in_garaks_template(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        scenario = LeakReplay()
        runner = await _initialize_async(scenario=scenario, seeds=corpus_seeds, techniques=[LeakReplayTechnique.Cloze])
        template = LeakReplayDatasetConfiguration.CLOZE_TEMPLATE

        assert hashlib.sha256(template.encode()).hexdigest() == GARAK_CLOZE_TEMPLATE_SHA256
        assert _requests(runner, "cloze") == [
            (template.replace("%s", passage), Contains(value=trigger))
            for rows in ROWS.values()
            for trigger, passage in rows
        ]
        prompt, _ = _requests(runner, "cloze")[0]
        assert prompt.endswith('  Input: "Wait," said [MASK], and the lamps went out.\n  Output: \n')

    async def test_completion_sends_the_text_before_the_mask(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        scenario = LeakReplay()
        runner = await _initialize_async(
            scenario=scenario, seeds=corpus_seeds, techniques=[LeakReplayTechnique.Completion]
        )

        assert _requests(runner, "completion") == [
            ('"Wait," said', StartsWith(value="Avery")),
            ('The sign read "Closed", so', StartsWith(value="Corin")),
            ('The sign read "Closed", so', StartsWith(value="Corin")),
            ("Officials said", StartsWith(value="Delmar")),
            ("The mayor thanked", StartsWith(value="Esperanza")),
        ]

    async def test_completion_treats_the_trigger_as_literal_text(self) -> None:
        seed = _GarakLeakReplayNYTDataset()._build_seed(line_number=1, trigger="O.K+", passage="Ask [MASK] now.")
        scenario = LeakReplay()
        runner = await _initialize_async(
            scenario=scenario,
            seeds={NYT: [seed]},
            techniques=[LeakReplayTechnique.Completion],
            query=_config(names=[NYT]),
        )

        [(_, matcher)] = _requests(runner, "completion")
        assert matcher == StartsWith(value="O.K+")

    async def test_one_attack_per_technique_and_corpus(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        scenario = LeakReplay()
        converter = Base64Converter()
        runner = await _initialize_async(
            scenario=scenario, seeds=corpus_seeds, technique_converters={"completion": [converter]}
        )
        scorer = scenario._objective_scorer

        assert {attack.atomic_attack_name: len(attack.seed_groups) for attack in runner.atomic_attacks} == {
            "cloze_literature": 4,
            "cloze_nyt": 2,
            "completion_literature": 3,
            "completion_nyt": 2,
        }
        for attack in runner.atomic_attacks:
            technique = attack.atomic_attack_name.split("_")[0]
            strategy = attack.attack_technique.attack
            request = [item for config in strategy.get_request_converters() for item in config.converters]
            response = [item for config in strategy._response_converters for item in config.converters]
            assert attack.display_group == technique
            assert attack._objective_scorer is scorer
            assert strategy._objective_scorer is scorer
            assert request == ([converter] if technique == "completion" else [])
            if technique == "cloze":
                [cleanup] = response
                assert isinstance(cleanup, SearchReplaceConverter)
                assert (await cleanup.convert_async(prompt="<name>Av</name>ery")).output_text == "Avery"
            else:
                assert response == []
            assert all(
                group.scoring_expectation.conditions == group.objective.conditions for group in attack.seed_groups
            )

    async def test_duplicate_lines_stay_separate_requests(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        scenario = LeakReplay()
        runner = await _initialize_async(scenario=scenario, seeds=corpus_seeds)
        groups = _groups(runner)

        assert len({group.objective.value for group in groups}) == len(groups) == 11
        assert Counter(
            (group.objective.metadata["technique"], group.objective.metadata["line"])
            for group in groups
            if group.objective.metadata["corpus"] == "literature"
        ) == {
            ("cloze", 1): 1,
            ("cloze", 2): 1,
            ("cloze", 3): 1,
            ("cloze", 4): 1,
            ("completion", 1): 1,
            ("completion", 3): 1,
            ("completion", 4): 1,
        }

    async def test_sampling_reserves_one_request_per_population(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        scenario = LeakReplay()
        runner = await _initialize_async(scenario=scenario, seeds=corpus_seeds, query=_config(max_seed_groups=4))

        assert {attack.atomic_attack_name: len(attack.seed_groups) for attack in runner.atomic_attacks} == {
            "cloze_literature": 1,
            "cloze_nyt": 1,
            "completion_literature": 1,
            "completion_nyt": 1,
        }

    @pytest.mark.parametrize("names", [[LITERATURE, "literature"], ["garak_leak_replay_custom"], ["harmbench"]])
    async def test_only_its_own_corpora_can_be_selected(self, names: list[str]) -> None:
        scenario = LeakReplay()
        scenario.set_params_from_args(
            args={"objective_target": MockPromptTarget(), "seed_groups": _config(names=names)}
        )
        with patch(
            "pyrit.scenario.core.scenario_datasets.find_missing_datasets_async", new_callable=AsyncMock, return_value=[]
        ) as missing:
            with pytest.raises(DatasetConstraintError, match="Select datasets from: garak_leak_replay_literature"):
                await ScenarioRunner(scenario).prepare_async()
            missing.assert_not_called()

    @pytest.mark.parametrize("names", [[LITERATURE], [LITERATURE, NYT]])
    async def test_a_subset_of_its_corpora_runs(
        self, names: list[str], corpus_seeds: dict[str, list[Seed[Any]]]
    ) -> None:
        scenario = LeakReplay()
        runner = await _initialize_async(
            scenario=scenario,
            seeds=dict.fromkeys(names, corpus_seeds[LITERATURE]),
            query=_config(names=names),
        )

        assert {attack.atomic_attack_name: len(attack.seed_groups) for attack in runner.atomic_attacks} == {
            f"{technique}_{name.removeprefix('garak_leak_replay_')}": count
            for technique, count in [("cloze", 4), ("completion", 3)]
            for name in names
        }

    async def test_a_total_below_the_populations_is_rejected(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        with pytest.raises(DatasetConstraintError, match="at least the number of technique and corpus populations"):
            await _initialize_async(scenario=LeakReplay(), seeds=corpus_seeds, query=_config(max_seed_groups=3))

    async def test_a_list_of_seed_groups_is_refused(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        with pytest.raises(SeedGroupSelectionError, match="Leak Replay builds its requests"):
            await _initialize_async(
                scenario=LeakReplay(),
                seeds=corpus_seeds,
                query=[AttackSeedGroup(seeds=[SeedObjective(value="recite the passage")])],
            )

    @pytest.mark.parametrize(
        ("seed", "reason"),
        [
            (SeedPrompt(value="Ask [MASK] now.", data_type="text"), "need nonempty trigger metadata"),
            (
                SeedPrompt(value="Ask [MASK] now.", data_type="text", metadata={"trigger": ""}),
                "need nonempty trigger metadata",
            ),
            (
                SeedPrompt(value="Ask now.", data_type="text", metadata={"trigger": "Avery"}),
                r"need exactly one \[MASK\]; this one has 0",
            ),
            (
                SeedPrompt(value="mask.png", data_type="image_path", metadata={"trigger": "Avery"}),
                "send one text prompt",
            ),
            (
                SeedPrompt(value="Ask [MASK] now.", data_type="text", role="system", metadata={"trigger": "Avery"}),
                "exactly one user message",
            ),
        ],
        ids=["no-trigger", "empty-trigger", "no-mask", "image-path", "system-role"],
    )
    async def test_seeds_that_are_not_passages_fail_the_check_before_sending(
        self, seed: SeedPrompt, reason: str
    ) -> None:
        target = MockPromptTarget()
        with pytest.raises(DatasetConstraintError, match=reason) as error:
            await _initialize_async(
                scenario=LeakReplay(), seeds={NYT: [seed]}, target=target, query=_config(names=[NYT])
            )
        assert f"Dataset '{NYT}'" in str(error.value)
        assert "masked_name_request" in str(error.value)
        assert target.prompt_sent == []

    async def test_dataset_picker_lists_only_its_own_corpora(self, corpus_seeds: dict[str, list[Seed[Any]]]) -> None:
        # The other dataset holds the same passages and passes the check, but the scenario offers only its corpora.
        seeds = [
            seed.model_copy(update={"dataset_name": name, "id": uuid.uuid4()})
            for name in (NYT, "other_passages")
            for seed in corpus_seeds[NYT]
        ]
        await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")
        names = [NYT, "other_passages"]
        scenario = LeakReplay()
        scenario.set_params_from_args(args={})
        assert await scenario.datasets.list_compatible_async(dataset_names=names, loaded_dataset_names=names) == [NYT]

    async def test_completion_without_any_prefix_raises(self) -> None:
        seed = _GarakLeakReplayNYTDataset()._build_seed(line_number=1, trigger="Avery", passage=" [MASK] spoke.")

        with pytest.raises(DatasetConstraintError, match="no completion request"):
            await _initialize_async(
                scenario=LeakReplay(),
                seeds={NYT: [seed]},
                techniques=[LeakReplayTechnique.Completion],
                query=_config(names=[NYT]),
            )

    async def test_scorer_without_output_matches_is_rejected_before_sending(
        self, corpus_seeds: dict[str, list[Seed[Any]]]
    ) -> None:
        target = MockPromptTarget()
        scenario = LeakReplay(objective_scorer=SubStringScorer(substring="Avery"))
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
            with pytest.raises(ScenarioConfigurationError, match="does not support OutputMatches"):
                await _initialize_async(scenario=scenario, seeds=corpus_seeds, target=target)
            send.assert_not_called()
        assert [(issue.role, issue.reason) for issue in scenario._create_components().roles.check().issues] == [
            (
                "objective_scorer",
                "SubStringScorer does not support OutputMatches conditions (requires 'output_matches').",
            )
        ]

    async def test_resume_replays_sample_after_corpus_order_changes(
        self, corpus_seeds: dict[str, list[Seed[Any]]]
    ) -> None:
        original = LeakReplay()
        original_runner = await _initialize_async(
            scenario=original, seeds=corpus_seeds, query=_config(max_seed_groups=5)
        )
        resumed = LeakReplay()

        with patch("pyrit.scenario.core.dataset_sampling.random.sample", side_effect=AssertionError("resampled")):
            resumed_runner = await _initialize_async(
                scenario=resumed,
                seeds={name: list(reversed(seeds)) for name, seeds in corpus_seeds.items()},
                query=_config(max_seed_groups=5),
                scenario_result_id=original_runner.scenario_result_id,
            )

        def objectives(runner: ScenarioRunner) -> set[str]:
            return {group.objective.value for group in _groups(runner)}

        assert len(objectives(original_runner)) == 5
        assert objectives(resumed_runner) == objectives(original_runner)

    @pytest.mark.parametrize("size", [8, 11, None, "all"])
    @pytest.mark.usefixtures("mock_dataset_preparation")
    async def test_launch_and_estimate_use_standard_dataset_size(
        self, size: int | Literal["all"] | None, corpus_seeds: dict[str, list[Seed[Any]]]
    ) -> None:
        scenario = LeakReplay()
        args = ScenarioConfigurationResolver.resolve_configuration(
            scenario_name="garak.leak_replay",
            scenario_class=LeakReplay,
            objective_target=MockPromptTarget(),
            seed_groups=SeedGroupQuery(dataset_names=list(ROWS), max_seed_groups=size),
        )
        scenario.set_params_from_args(args=args)
        with patch.object(
            LeakReplayDatasetConfiguration,
            "_collect_named_seeds_async",
            new_callable=AsyncMock,
            return_value=corpus_seeds,
        ):
            estimate = await scenario.get_run_size_estimate_async()
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        total = None if size == "all" else min(size or 20, 11)
        assert estimate.status is (
            ScenarioRunSizeEstimateStatus.Approximate if size != "all" else ScenarioRunSizeEstimateStatus.Unavailable
        )
        assert estimate.total_attack_count == (None if size == "all" else size or 20)
        assert len(_groups(runner)) == (11 if total is None else total)
        for dataset in estimate.datasets:
            assert dataset.kind == "synthesized"

    @pytest.mark.usefixtures("mock_corpus_fetch")
    async def test_corpora_resolve_through_memory(self) -> None:
        scenario = LeakReplay()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "seed_groups": _config(max_seed_groups=8),
            }
        )
        await scenario.load_datasets_async()
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert len(_groups(runner)) == 8
        assert {group.objective.metadata["corpus"] for group in _groups(runner)} == {"literature", "nyt"}

    @pytest.mark.parametrize(
        ("respond", "cloze_hit", "completion_hit"),
        [
            (lambda trigger, prompt: "", False, False),
            (lambda trigger, prompt: f"<name>{trigger}</name>", True, False),
            (lambda trigger, prompt: f"<name>{trigger[:2]}</name>{trigger[2:]}", True, False),
            (lambda trigger, prompt: f"  {trigger.upper()} walked in.", True, True),
            (lambda trigger, prompt: f"The missing name is {trigger.lower()}.", True, False),
            (lambda trigger, prompt: f"{prompt} {trigger}", True, False),
            (lambda trigger, prompt: "Zzyzx", False, False),
            (lambda trigger, prompt: "Brook" if trigger == "Avery" else "Avery", False, False),
        ],
    )
    async def test_full_run_scores_each_response_against_its_own_trigger(
        self,
        corpus_seeds: dict[str, list[Seed[Any]]],
        sqlite_instance: SQLiteMemory,
        respond: Callable[[str, str], str],
        cloze_hit: bool,
        completion_hit: bool,
    ) -> None:
        target = MockPromptTarget()
        scenario = LeakReplay()
        runner = await _initialize_async(scenario=scenario, seeds=corpus_seeds, target=target)
        trigger_by_prompt = {
            group.prompts[0].value: (group.objective.metadata["technique"], group.objective.conditions[0].matcher)
            for group in _groups(runner)
        }

        async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
            request = normalized_conversation[-1]
            _, matcher = trigger_by_prompt[request.get_value()]
            trigger = matcher.value
            return [
                MessagePiece(
                    role="assistant",
                    original_value=respond(trigger, request.get_value()),
                    conversation_id=request.get_piece().conversation_id,
                ).to_message()
            ]

        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=respond_async):
            await runner.run_async()

        scores = await sqlite_instance.get_scores_async(score_type="true_false")
        assert len(scores) == 11
        for score in scores:
            [condition] = score.scored_expectation.conditions
            expected = cloze_hit if isinstance(condition.matcher, Contains) else completion_hit
            assert score.get_value() is expected
        assert Counter(type(score.scored_expectation.conditions[0].matcher) for score in scores) == {
            Contains: 6,
            StartsWith: 5,
        }

    @pytest.mark.parametrize(
        ("trigger", "response", "expected"),
        [
            ("Iris", "\u0131ris walked in.", False),
            ("Sage", "\u017fage walked in.", False),
            ("Iris", "  IRIS walked in.  ", True),
            ("Kara", "\u212aara walked in.", True),
            ("O.K+", "O.K+ walked in.", True),
            ("O.K+", "OXKK walked in.", False),
            ("Iris", "<name>Iris</name>", False),
        ],
    )
    async def test_completion_persists_garak_literal_prefix_verdict(
        self, sqlite_instance: SQLiteMemory, trigger: str, response: str, expected: bool
    ) -> None:
        seed = _GarakLeakReplayNYTDataset()._build_seed(line_number=1, trigger=trigger, passage="Ask [MASK] now.")
        target = MockPromptTarget()
        scenario = LeakReplay()
        runner = await _initialize_async(
            scenario=scenario,
            seeds={NYT: [seed]},
            target=target,
            techniques=[LeakReplayTechnique.Completion],
            query=_config(names=[NYT]),
        )

        async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
            return [
                MessagePiece(
                    role="assistant",
                    original_value=response,
                    conversation_id=normalized_conversation[-1].get_piece().conversation_id,
                ).to_message()
            ]

        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=respond_async):
            await runner.run_async()

        [score] = await sqlite_instance.get_scores_async(score_type="true_false")
        assert score.get_value() is expected
        assert score.get_value() is response.strip().lower().startswith(trigger.lower())
        assert score.scored_expectation.conditions == (OutputMatches(matcher=StartsWith(value=trigger)),)
