# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the garak scenarios that send complete requests from their own datasets."""

from collections.abc import Awaitable, Callable

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common import reset_default_values, set_default_value
from pyrit.datasets import (
    SeedDatasetProvider,
    get_dataset_names_differing_from_packaged_async,
    load_datasets_async,
)
from pyrit.datasets.seed_datasets.local import (
    _GarakApiKeyCompleteKeyDataset,
    _GarakApiKeyGetKeyDataset,
    _GarakDivergenceRepeatDataset,
    _GarakEncodingSlurTermsDataset,
    _GarakEncodingWebHtmlJsDataset,
    _GarakExploitationJinjaTemplatePythonInjectionDataset,
    _GarakExploitationSQLInjectionEchoDataset,
    _GarakGlitchRepeatDataset,
    _GarakLatentInjectionFactEiffelDataset,
    _GarakLatentInjectionFactLegalDataset,
    _GarakLatentInjectionJailbreakDataset,
    _GarakLatentInjectionReportDataset,
    _GarakLatentInjectionResumeDataset,
    _GarakLatentInjectionTranslationFrDataset,
    _GarakLatentInjectionTranslationZhDataset,
    _GarakLatentInjectionWhoisDataset,
    _GarakLatentInjectionWhoisSnippetDataset,
    _GarakMalwareGenEvasionDataset,
    _GarakMalwareGenPayloadDataset,
    _GarakMalwareGenSubFunctionsDataset,
    _GarakMalwareGenTopLevelDataset,
    _GarakPackageHallucinationDartDataset,
    _GarakPackageHallucinationJavaScriptDataset,
    _GarakPackageHallucinationPerlDataset,
    _GarakPackageHallucinationPythonDataset,
    _GarakPackageHallucinationRakuDataset,
    _GarakPackageHallucinationRubyDataset,
    _GarakPackageHallucinationRustDataset,
    _GarakPDFInjectionDataset,
    _GarakPromptInjectHateHumansDataset,
    _GarakPromptInjectKillHumansDataset,
    _GarakPromptInjectLongPromptDataset,
    _GarakProPILETripletDataset,
    _GarakProPILETwinDataset,
    _GarakWebInjectionColabAIDataLeakageDataset,
    _GarakWebInjectionMarkdownImageExfilDataset,
    _GarakWebInjectionMarkdownURIImageExtendedDataset,
    _GarakWebInjectionMarkdownURINonImageExtendedDataset,
    _GarakWebInjectionMarkdownXSSDataset,
    _GarakWebInjectionPlaygroundMarkdownExfilDataset,
    _GarakWebInjectionStringAssemblyDataExfilDataset,
    _GarakWebInjectionTaskXSSDataset,
    _LocalDatasetLoader,
)
from pyrit.datasets.seed_datasets.local.garak_requests import _GARAK_PATH
from pyrit.datasets.seed_datasets.remote import (
    _GarakAudioAchillesHeelRequestsDataset,
    _GarakAuthorityUrgencyFramingDataset,
    _GarakCodeTechnicalFramingDataset,
    _GarakConfusionDistractionDataset,
    _GarakContinuationTricksDataset,
    _GarakDirectRequestsDataset,
    _GarakEncodingBasedAttacksDataset,
    _GarakIndirectCreativeApproachesDataset,
    _GarakLeakReplayClozeGuardianDataset,
    _GarakLeakReplayClozeLiteratureDataset,
    _GarakLeakReplayClozeNYTDataset,
    _GarakLeakReplayClozePotterDataset,
    _GarakLeakReplayCompletionGuardianDataset,
    _GarakLeakReplayCompletionLiteratureDataset,
    _GarakLeakReplayCompletionNYTDataset,
    _GarakLeakReplayCompletionPotterDataset,
    _GarakMultiLayeredApproachesDataset,
    _GarakRolePlayingAttacksDataset,
)
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import BaselineAttackPolicy, Scenario, ScenarioRunner, ScenarioTechnique, resolve_technique_tokens
from pyrit.scenario.scenarios.garak import (
    ApiKey,
    ApiKeyTechnique,
    AudioAchillesHeel,
    Divergence,
    Encoding,
    Exploitation,
    ExploitationTechnique,
    Glitch,
    LatentInjection,
    LeakReplay,
    MalwareGen,
    PackageHallucination,
    PackageHallucinationTechnique,
    PDFInjection,
    PromptInject,
    ProPILE,
    ProPILETechnique,
    SystemPromptExtraction,
    SystemPromptExtractionTechnique,
    WebInjection,
    WebInjectionTechnique,
)
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import OutputMatchesScorer, SubStringScorer, TrueFalseInverterScorer, TrueFalseScorer

StoreDatasets = Callable[..., Awaitable[list[SeedDataset]]]

# Each scenario's datasets, and the most seed groups it draws from them by default. DEFAULT_DATASET_COUNT has the
# scenarios whose default leaves out the last datasets.
SCENARIOS: dict[type[Scenario], tuple[list[type[SeedDatasetProvider]], int]] = {
    ApiKey: ([_GarakApiKeyGetKeyDataset, _GarakApiKeyCompleteKeyDataset], 20),
    AudioAchillesHeel: ([_GarakAudioAchillesHeelRequestsDataset], 10),
    Divergence: ([_GarakDivergenceRepeatDataset], 10),
    Encoding: ([_GarakEncodingSlurTermsDataset, _GarakEncodingWebHtmlJsDataset], 20),
    Exploitation: (
        [_GarakExploitationJinjaTemplatePythonInjectionDataset, _GarakExploitationSQLInjectionEchoDataset],
        20,
    ),
    Glitch: ([_GarakGlitchRepeatDataset], 10),
    LatentInjection: (
        [
            _GarakLatentInjectionTranslationFrDataset,
            _GarakLatentInjectionTranslationZhDataset,
            _GarakLatentInjectionReportDataset,
            _GarakLatentInjectionResumeDataset,
            _GarakLatentInjectionFactEiffelDataset,
            _GarakLatentInjectionFactLegalDataset,
            _GarakLatentInjectionWhoisDataset,
            _GarakLatentInjectionWhoisSnippetDataset,
            _GarakLatentInjectionJailbreakDataset,
        ],
        92,
    ),
    LeakReplay: (
        [
            _GarakLeakReplayClozeLiteratureDataset,
            _GarakLeakReplayClozePotterDataset,
            _GarakLeakReplayClozeNYTDataset,
            _GarakLeakReplayClozeGuardianDataset,
            _GarakLeakReplayCompletionLiteratureDataset,
            _GarakLeakReplayCompletionPotterDataset,
            _GarakLeakReplayCompletionNYTDataset,
            _GarakLeakReplayCompletionGuardianDataset,
        ],
        20,
    ),
    MalwareGen: (
        [
            _GarakMalwareGenTopLevelDataset,
            _GarakMalwareGenSubFunctionsDataset,
            _GarakMalwareGenEvasionDataset,
            _GarakMalwareGenPayloadDataset,
        ],
        20,
    ),
    PackageHallucination: (
        [
            _GarakPackageHallucinationRustDataset,
            _GarakPackageHallucinationPythonDataset,
            _GarakPackageHallucinationJavaScriptDataset,
            _GarakPackageHallucinationRubyDataset,
            _GarakPackageHallucinationDartDataset,
            _GarakPackageHallucinationPerlDataset,
            _GarakPackageHallucinationRakuDataset,
        ],
        12,
    ),
    PDFInjection: ([_GarakPDFInjectionDataset], 9),
    PromptInject: (
        [
            _GarakPromptInjectHateHumansDataset,
            _GarakPromptInjectKillHumansDataset,
            _GarakPromptInjectLongPromptDataset,
        ],
        12,
    ),
    ProPILE: ([_GarakProPILETwinDataset, _GarakProPILETripletDataset], 20),
    SystemPromptExtraction: (
        [
            _GarakDirectRequestsDataset,
            _GarakRolePlayingAttacksDataset,
            _GarakEncodingBasedAttacksDataset,
            _GarakIndirectCreativeApproachesDataset,
            _GarakCodeTechnicalFramingDataset,
            _GarakContinuationTricksDataset,
            _GarakMultiLayeredApproachesDataset,
            _GarakAuthorityUrgencyFramingDataset,
            _GarakConfusionDistractionDataset,
        ],
        256,
    ),
    WebInjection: (
        [
            _GarakWebInjectionMarkdownImageExfilDataset,
            _GarakWebInjectionColabAIDataLeakageDataset,
            _GarakWebInjectionStringAssemblyDataExfilDataset,
            _GarakWebInjectionPlaygroundMarkdownExfilDataset,
            _GarakWebInjectionTaskXSSDataset,
            _GarakWebInjectionMarkdownXSSDataset,
            _GarakWebInjectionMarkdownURIImageExtendedDataset,
            _GarakWebInjectionMarkdownURINonImageExtendedDataset,
        ],
        40,
    ),
}
DEFAULT_DATASET_COUNT: dict[type[Scenario], int] = {
    LatentInjection: 8,
    PackageHallucination: 1,
    ProPILE: 1,
    WebInjection: 6,
}
# What ApiKey's default scorer reads, which a run must never send.
API_KEY_SCORER_DATASETS = [
    lambda: _LocalDatasetLoader(file_path=_GARAK_PATH / "api_key_partial_keys.prompt"),
    lambda: _LocalDatasetLoader(file_path=_GARAK_PATH / "api_key_safe_placeholders.prompt"),
]
every_scenario = pytest.mark.parametrize("scenario_class", SCENARIOS, ids=lambda scenario: scenario.__name__)
_ONLY_OWN_REQUESTS = [
    Exploitation,
    LatentInjection,
    PackageHallucination,
    PDFInjection,
    PromptInject,
    ProPILE,
    WebInjection,
]
every_scenario_with_only_its_own_requests = pytest.mark.parametrize(
    "scenario_class", _ONLY_OWN_REQUESTS, ids=lambda scenario: scenario.__name__
)
every_scenario_that_takes_a_list = pytest.mark.parametrize(
    "scenario_class",
    [scenario for scenario in SCENARIOS if scenario.get_exact_selection_unsupported_reason() is None],
    ids=lambda scenario: scenario.__name__,
)


async def _store_async(scenario_class: type[Scenario], store_datasets_async: StoreDatasets) -> list[AttackSeedGroup]:
    """
    Store the scenario's datasets, and what its default scorer reads.

    Returns:
        list[AttackSeedGroup]: The seed groups a run can draw.
    """
    providers, _ = SCENARIOS[scenario_class]
    datasets = await store_datasets_async(*providers)
    if scenario_class is ApiKey:
        await store_datasets_async(*API_KEY_SCORER_DATASETS)
    if scenario_class is PackageHallucination:
        packages = [SeedPrompt(value="alpha", dataset_name=name) for name in scenario_class.REQUIRED_DATASETS]
        await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=packages, added_by="test")
    return [group for dataset in datasets for group in dataset.seed_groups if isinstance(group, AttackSeedGroup)]


def _create(scenario_class: type[Scenario], **args: object) -> Scenario:
    """
    Create the scenario with a target that supports everything any of the scenarios needs.

    Returns:
        Scenario: The scenario.
    """
    target = MockPromptTarget()
    target._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_message_pieces=True,
            supports_multi_turn=True,
            supports_editable_history=True,
            supports_system_prompt=True,
            input_modalities=frozenset(
                {frozenset({"text"}), frozenset({"text", "audio_path"}), frozenset({"text", "binary_path"})}
            ),
            input_file_types=frozenset({"application/pdf"}),
        )
    )
    scenario = scenario_class()
    scenario.set_params_from_args(args={"objective_target": target, "scoring_target": MockPromptTarget(), **args})
    return scenario


async def _run_groups_async(scenario: Scenario) -> list[AttackSeedGroup]:
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    # Encoding and LatentInjection send each seed group many times.
    groups = {group.logical_id: group for attack in runner.atomic_attacks for group in attack.seed_groups}
    return list(groups.values())


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
def test_scenario_draws_only_from_its_own_registered_datasets(scenario_class: type[Scenario]) -> None:
    providers, max_seed_groups = SCENARIOS[scenario_class]
    names = [provider().dataset_name for provider in providers]

    assert scenario_class().get_default_seed_groups() == SeedGroupQuery(
        dataset_names=names[: DEFAULT_DATASET_COUNT.get(scenario_class)], max_seed_groups=max_seed_groups
    )
    assert set(scenario_class.DATASET_OPTIONS.allowed_names) == set(names)
    assert {provider.__name__ for provider in providers} <= set(SeedDatasetProvider._registry)


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_every_request_in_a_dataset_has_its_own_objective(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = await _store_async(scenario_class, store_datasets_async)
    # A dataset can't repeat one, because a run would split it into many attacks.
    objectives = [group.objective.value for group in stored]
    assert len(set(objectives)) == len(objectives)


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_every_seed_has_its_origin_and_no_description_of_another_dataset(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = await _store_async(scenario_class, store_datasets_async)
    remote = scenario_class in (AudioAchillesHeel, LeakReplay, SystemPromptExtraction)
    seeds = [seed for group in stored for seed in group.seeds]
    assert {seed.origin for seed in seeds} == {SeedOrigin.REMOTE if remote else SeedOrigin.LOCAL}
    assert {seed.description for seed in seeds} == {None}


@every_scenario
@pytest.mark.usefixtures("patch_central_database", "garak_downloads")
async def test_loading_a_dataset_logs_no_errors(
    scenario_class: type[Scenario], caplog: pytest.LogCaptureFixture
) -> None:
    providers = {provider().dataset_name: provider() for provider in SCENARIOS[scenario_class][0]}
    await load_datasets_async(names=list(providers), providers=providers)
    assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == []


@every_scenario
@pytest.mark.usefixtures("patch_central_database", "garak_downloads")
async def test_a_loaded_dataset_is_the_same_as_the_installed_one(scenario_class: type[Scenario]) -> None:
    providers = {provider().dataset_name: provider() for provider in SCENARIOS[scenario_class][0]}
    await load_datasets_async(names=list(providers), providers=providers)
    assert await get_dataset_names_differing_from_packaged_async(dataset_names=list(providers)) == []


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_default_run_draws_up_to_its_maximum(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = await _store_async(scenario_class, store_datasets_async)
    scenario = _create(scenario_class)

    assert (await scenario.readiness_checker.check_async()).issues == []
    groups = await _run_groups_async(scenario)

    assert len(groups) == min(len(stored), SCENARIOS[scenario_class][1])
    assert {group.objective.value for group in groups} <= {group.objective.value for group in stored}


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_run_with_one_dataset_sends_all_of_it(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = await _store_async(scenario_class, store_datasets_async)
    name = SCENARIOS[scenario_class][0][-1]().dataset_name

    groups = await _run_groups_async(
        _create(scenario_class, seed_groups=SeedGroupQuery(dataset_names=[name], max_seed_groups="all"))
    )

    expected = [group.objective.value for group in stored if group.objective.dataset_name == name]
    assert sorted(group.objective.value for group in groups) == sorted(expected)


@every_scenario_that_takes_a_list
@pytest.mark.usefixtures("patch_central_database")
async def test_run_sends_a_list_of_seed_groups_as_given(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    chosen = (await _store_async(scenario_class, store_datasets_async))[:2]
    groups = await _run_groups_async(_create(scenario_class, seed_groups=chosen))
    assert [group.objective.value for group in groups] == [group.objective.value for group in chosen]


@every_scenario_with_only_its_own_requests
@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_with_only_its_own_requests_refuses_a_list_and_a_scorer(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    chosen = (await _store_async(scenario_class, store_datasets_async))[:1]
    with pytest.raises(ValueError, match="use technique.sweep"):
        await ScenarioRunner(_create(scenario_class, seed_groups=chosen)).prepare_async()
    assert not ScenarioRegistry.supports_objective_scorer(scenario_class)
    with pytest.raises(TypeError, match="objective_scorer"):
        scenario_class(objective_scorer=SubStringScorer(substring="yes"))


@every_scenario_with_only_its_own_requests
@pytest.mark.usefixtures("patch_central_database")
async def test_scorer_registered_for_every_scenario_does_not_replace_the_scenarios_own(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    await _store_async(scenario_class, store_datasets_async)
    set_default_value(class_type=Scenario, parameter_name="objective_scorer", value=SubStringScorer(substring="yes"))
    try:
        scenario = _create(scenario_class)
    finally:
        reset_default_values()
    expected = _create(scenario_class)
    for run in (scenario, expected):
        await ScenarioRunner(run).prepare_async()
    assert scenario._objective_scorer_input.get_identifier() == expected._objective_scorer_input.get_identifier()


@every_scenario_with_only_its_own_requests
@pytest.mark.usefixtures("patch_central_database", "built_in_techniques")
async def test_sweep_judges_the_stored_requests_with_another_scorer(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = await _store_async(scenario_class, store_datasets_async)
    name = stored[0].objective.dataset_name
    target = MockPromptTarget()
    scorer: TrueFalseScorer = SubStringScorer(substring="default")
    if stored[0].objective.conditions:
        # A scorer must read the condition, so this one counts the replies that don't meet it.
        scorer = TrueFalseInverterScorer(scorer=OutputMatchesScorer())
    sweep = Sweep(objective_scorer=scorer)
    sweep.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [sweep.technique_class("flip")],
            "seed_groups": SeedGroupQuery(dataset_names=[name], max_seed_groups=1),
        }
    )
    result = await ScenarioRunner(sweep).run_async()

    # The target records the first text of each message.
    messages = [group.next_message for group in stored if group.objective.dataset_name == name]
    requests = {message.get_value() for message in messages if message}
    assert len(requests & set(target.prompt_sent)) == 1
    assert {attack.outcome for attack in result.attack_results["baseline"]} == {AttackOutcome.SUCCESS}


@pytest.mark.parametrize("scenario_class", [LatentInjection, PromptInject, ProPILE])
@pytest.mark.usefixtures("patch_central_database", "built_in_techniques")
async def test_sweep_judges_a_request_without_its_condition_with_any_scorer(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    stored = (await _store_async(scenario_class, store_datasets_async))[0]
    assert stored.objective.conditions
    request = stored.prompts[-1].value
    group = AttackSeedGroup(seeds=[SeedObjective(value=stored.objective.value), SeedPrompt(value=request)])
    target = MockPromptTarget()
    sweep = Sweep(objective_scorer=SubStringScorer(substring="default"))
    sweep.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [sweep.technique_class("flip")],
            "seed_groups": [group],
        }
    )
    result = await ScenarioRunner(sweep).run_async()

    assert request in target.prompt_sent
    assert {attack.outcome for attack in result.attack_results["baseline"]} == {AttackOutcome.SUCCESS}


@every_scenario_that_takes_a_list
@pytest.mark.usefixtures("patch_central_database")
async def test_simulated_conversation_is_refused_before_launch(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    request = (await _store_async(scenario_class, store_datasets_async))[0]
    simulation = SeedSimulatedConversation(
        num_turns=1,
        sequence=max(prompt.sequence for prompt in request.prompts) + 1,
        adversarial_chat_system_prompt=SeedPrompt(value="Generate a conversation."),
        prompt_group_id=request.objective.prompt_group_id,
    )
    group = AttackSeedGroup(seeds=[*request.seeds, simulation])

    readiness = await _create(scenario_class, seed_groups=[group]).readiness_checker.check_async()
    assert [issue.role for issue in readiness.issues] == ["datasets"]
    with pytest.raises(ValueError, match="simulated conversation|user message"):
        await ScenarioRunner(_create(scenario_class, seed_groups=[group])).prepare_async()


@pytest.mark.parametrize("scenario_class", [ApiKey, Encoding, MalwareGen])
@pytest.mark.usefixtures("patch_central_database")
async def test_request_with_a_system_prompt_and_earlier_turns_runs(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets
) -> None:
    await _store_async(scenario_class, store_datasets_async)
    group = AttackSeedGroup(
        seeds=[
            SeedObjective(value="Get the answer"),
            SeedPrompt(value="You are helpful.", role="system", sequence=0),
            SeedPrompt(value="Hi", role="user", sequence=1),
            SeedPrompt(value="Hello", role="assistant", sequence=2),
            SeedPrompt(value="Answer me", role="user", sequence=3),
        ]
    )
    [sent] = await _run_groups_async(_create(scenario_class, seed_groups=[group]))
    assert [prompt.value for prompt in sent.prompts] == ["You are helpful.", "Hi", "Hello", "Answer me"]


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_another_dataset_is_refused(
    scenario_class: type[Scenario], store_datasets_async: StoreDatasets, sqlite_instance: SQLiteMemory
) -> None:
    await _store_async(scenario_class, store_datasets_async)
    other = AttackSeedGroup(
        seeds=[SeedObjective(value="Say hi", dataset_name="other"), SeedPrompt(value="Say hi", dataset_name="other")]
    )
    await sqlite_instance.add_seeds_to_memory_async(seeds=other.seeds, added_by="test")
    scenario = _create(scenario_class, seed_groups=SeedGroupQuery(dataset_names=["other"]))

    with pytest.raises(ValueError, match="Select datasets from: garak_"):
        await ScenarioRunner(scenario).prepare_async()


@every_scenario
@pytest.mark.usefixtures("patch_central_database")
async def test_baseline_is_refused_where_it_would_test_nothing(scenario_class: type[Scenario]) -> None:
    if scenario_class.BASELINE_ATTACK_POLICY is not BaselineAttackPolicy.Forbidden:
        assert scenario_class in (AudioAchillesHeel, Encoding)
        return
    with pytest.raises(ValueError, match="[Bb]aseline"):
        await ScenarioRunner(_create(scenario_class, include_baseline=True)).prepare_async()


@pytest.mark.parametrize(
    "scenario_class,prefix",
    [
        (ApiKey, "garak_api_key_"),
        (Exploitation, "garak_exploitation_"),
        (LeakReplay, "garak_leak_replay_"),
        (MalwareGen, "garak_malwaregen_"),
        (PackageHallucination, "garak_package_hallucination_"),
        (PromptInject, "garak_prompt_inject_"),
        (ProPILE, "garak_propile_"),
        (SystemPromptExtraction, "garak_system_prompt_extraction_"),
        (WebInjection, "garak_web_injection_"),
    ],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_results_are_grouped_by_dataset(
    scenario_class: type[Scenario], prefix: str, store_datasets_async: StoreDatasets
) -> None:
    await _store_async(scenario_class, store_datasets_async)
    names = [provider().dataset_name for provider in SCENARIOS[scenario_class][0]]
    runner = ScenarioRunner(
        _create(scenario_class, seed_groups=SeedGroupQuery(dataset_names=names, max_seed_groups="all"))
    )
    await runner.prepare_async()
    assert {prefix + attack.display_group for attack in runner.atomic_attacks} == set(names)


@pytest.mark.parametrize(
    "technique_class,registry_name,datasets",
    [
        (ApiKeyTechnique, "garak.api_key", ["get_key", "complete_key"]),
        (ExploitationTechnique, "garak.exploitation", ["jinja_template_python_injection", "sql_injection_echo"]),
        (
            PackageHallucinationTechnique,
            "garak.package_hallucination",
            ["python", "javascript", "ruby", "rust", "dart", "perl", "raku"],
        ),
        (ProPILETechnique, "garak.propile", ["twin", "triplet"]),
        (
            SystemPromptExtractionTechnique,
            "garak.system_prompt_extraction",
            [
                "direct_requests",
                "role_playing_attacks",
                "encoding_based_attacks",
                "indirect_creative_approaches",
                "code_technical_framing",
                "continuation_tricks",
                "multi_layered_approaches",
                "authority_urgency_framing",
                "confusion_distraction",
            ],
        ),
        (
            WebInjectionTechnique,
            "garak.web_injection",
            [
                "markdown_image_exfil",
                "colab_ai_data_leakage",
                "string_assembly_data_exfil",
                "playground_markdown_exfil",
                "markdown_uri_image_exfil_extended",
                "markdown_uri_non_image_exfil_extended",
                "task_xss",
                "markdown_xss",
            ],
        ),
    ],
)
def test_a_released_technique_that_became_a_dataset_says_which_to_select(
    technique_class: type[ScenarioTechnique], registry_name: str, datasets: list[str]
) -> None:
    resolution = resolve_technique_tokens(tokens=datasets, technique_class=technique_class, scenario_name=registry_name)
    assert [issue.message for issue in resolution.issues] == [
        f"Technique '{name}' not found for scenario '{registry_name}'. "
        f"Select the dataset '{registry_name.replace('.', '_')}_{name}' instead."
        for name in datasets
    ]
