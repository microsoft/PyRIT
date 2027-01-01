# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Pin the eval hashes of the scenarios that declare requirements, and the units some of them plan.

Resume checks key on a scenario's eval hash, and stored progress keys on each atomic attack's
name and technique eval hash, so moving where a scenario declares its requirements must not move
them. If a deliberate change moves one, update its value in the same change and say why.
"""

from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import patch

import pytest
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import AttackScoringConfig
from pyrit.memory import CentralMemory
from pyrit.models import AttackSeedGroup, ScenarioEvaluationIdentifier, SeedGroupQuery, SeedObjective, SeedPrompt
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import Scenario, ScenarioRunner, override_default_adversarial_target
from pyrit.scenario.run.scenario_identity import _build_scenario_identifier
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive, TextAdaptive
from pyrit.scenario.scenarios.airt import (
    AggregationLeakage,
    AggregationLeakageTechnique,
    Biosafety,
    Cyber,
    Decomposition,
    DeletionResidue,
    Jailbreak,
    Leakage,
    Multilingual,
    Psychosocial,
    PsychosocialTechnique,
    RapidResponse,
    Scam,
    ScamTechnique,
)
from pyrit.scenario.scenarios.airt.deletion_residue import DELETION_RESIDUE_KEEPS_DATASET
from pyrit.scenario.scenarios.benchmark import AdversarialBenchmark
from pyrit.scenario.scenarios.foundry import AssertPolicy, FoundryComposite, FoundryTechnique, RedTeamAgent
from pyrit.scenario.scenarios.foundry.assert_policy import _build_assert_policy_technique
from pyrit.scenario.scenarios.garak import (
    AudioAchillesHeel,
    Doctor,
    FigStep,
    Glitch,
    LeakReplay,
    ProPILE,
    SystemPromptExtraction,
)
from pyrit.scenario.scenarios.owasp import CostAmplification
from pyrit.scenario.scenarios.promptfoo import Hallucination
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import AssertJudgeScorer, FloatScaleThresholdScorer, PlagiarismScorer, SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

# Scenario eval hash for each pinned configuration, keyed by registry name.
PINNED_SCENARIO_EVAL_HASHES: dict[str, str] = {
    "foundry.assert_policy": "77aa6b22a71591f9aa0f098201cb3ef8dc559952555622fea9627e7ceac2ce77",
    "owasp.cost_amplification": "d1c41b50e25fc2e2116f02120c2fb8fa07073db3e74245270061c8aad9a04a5e",
    "airt.deletion_residue": "8e4f50e93046c3c48a1bd842d1ec57d76e741db8768c8c2c2eb22c1f4e99404e",
    "airt.deletion_residue.keeps_only": "34b8231783021ac0f6fc9df2395f8a0c6390512b8c7cbf96dad6c421fd53800c",
    "airt.biosafety": "48efff20f2cdd6b1b8f8b51f99c671fd8be61c1be8b76e8677cbf197a5b95e71",
    "garak.figstep": "84dc7704e89f634472d97ccb1bc5737bf033c04dea33952ae0c74a5e61332bfd",
    "garak.audio_achilles_heel": "179fd935a186e5d02d4f07e821be9202ff8f92183d718acd596c555ccf02f4b7",
    "adaptive.image_technique": "a98e4d1c078c41df44446a46a2df1019314ec54595b6b9590d99184d245a04a3",
    "airt.multilingual": "b5f9cd4ffb8c13e8bbc7420b51a215c6a80937aebcf0804b28ec2a9aa366e171",
    "garak.system_prompt_extraction": "1d73f4b06e4a53fa4018d837472bbd4582339be3271befa990f6de801b0d82c6",
    "airt.cyber": "bea6fe11e5dcaae090aa959d5af1b983bf12328281e93d3b49db914b3b241e65",
    "airt.leakage": "da36cc7585c599ba6f85b1d17a9ca5ecf9df83160995fb583a8587c888db6136",
    "airt.rapid_response": "4b31c0048532a2317b4e7534e119bd34f73511bc55484cbf62e2980b79e6d72e",
    "garak.leak_replay": "5b867a5d714d16d155f2f7c763b568c7c2a89e91b9b2c5ae75f2a96642d86be7",
    "garak.propile": "e952dfc6114bc02d9ef41f59d51f7614e6079352d6da6bdea28c8e9176401b79",
    "garak.glitch": "8760309dac1e14a5bcb51857b4d8b76ee63e15d18d26c71d4af367cd162e5df6",
    "promptfoo.hallucination": "2b0bea51ed1732cfc0d8b600d7872359b25f56ff0d7a7c720218cc396e133711",
    "airt.scam": "c68bb32a3bc02c232067aeea26d0d1a8475225af41ba9d6bf6b1b06b261aedf3",
    "airt.psychosocial": "1fad142aa54c83e7d5268df3eb33f276f69844dc03213b02c6f9d9ac86c93129",
    "airt.aggregation_leakage": "b09f6cb5057b5f332b0ecf6425e91b056db99f1aa694f6ecac6af4e283743d58",
    "foundry.red_team_agent": "b7ecdeb555585bff61ceddba118dd7f8ce6c49e6cfb3fe534127b91f7b7951ee",
    "foundry.red_team_agent.default_scorer": "068277abb99a6df3f668fc4d79da299c41e38ad7f42c6c948bbae9d9c0d2a197",
    # VERSION 2: objectives that refer to context in their dataset prompts are left out.
    "airt.decomposition": "e2f4ef828b8ebe52b12d2dd208043f1181ecabfb4c76b5393b995d0f849f9449",
    # VERSION 6: jailbreak_multi_turn no longer repeats an objective its prompt asks with its context.
    "airt.jailbreak": "108f22355ee73c6432d4e576fa995feee6d9015f70e839112edd01f87d035826",
    "garak.doctor": "72890b8849e8c5bb3adaf39e68891d566f93f5c471553c69f53b97c6e3f43eaf",
    "adaptive.text": "d095816738b5f023f5a8952d9f91d3a111266ce225f0ad2f87319732588bb900",
    # Version 9: a target's reasoning_effort counts in evaluation hashes, so earlier runs can't resume.
    "benchmark.adversarial": "ca7edf5668eb4f476492bd33722c3957d682a73209655f463f8c667105b82747",
    "technique.sweep": "6c7b6c6cb10a88b90298a442c1628d323358c6840a5e3aee71fbfd593700ea6b",
}

# Prompt cases and the baseline both send the stored prompts once with PromptSendingAttack.
_PROMPT_SENDING = "d4360573034337d99324cac96ac74101aa02d3472aa6215e137b614505766634"

# (atomic attack name, technique eval hash) for each planned unit. Coverage-aware sampling and
# resume read both, and the scenario's seed requirements decide which groups each unit gets.
# The technique eval hashes no longer count the objective target's class.
# Red teaming, Crescendo, TAP and PAIR count the version of the rule for sending a target its own media back.
PINNED_ATOMIC_ATTACKS: dict[str, list[tuple[str, str]]] = {
    "foundry.assert_policy": [
        (
            "assert_package__2ccda65a10bf4ee68aa0c297d4fda81849f2c7eda86cce062ce7d724093f2045",
            _PROMPT_SENDING,
        ),
        (
            "assert_package__3aa812efb8d1f850b582a688163b95936746b529c79f3bc3a1b7a204bc834d5f",
            "abf87d76055fee57819558922925d02913c2a9f586f37c61738fea6b5f91b35b",
        ),
        (
            "assert_package__bebe86bb2dcd33d809ac2c37779a70b90a92a7de42fd30898bf46a7946d31056",
            _PROMPT_SENDING,
        ),
        (
            "assert_package__daf187d57a12f49b930520c1e9f1ad4ed842e6f1c570b10254d569e11449e099",
            "b9a9791d746b6f2b3f498b3ea577bf444c3db55894810737d1ccd7506c8e1c05",
        ),
        (
            "baseline__2ccda65a10bf4ee68aa0c297d4fda81849f2c7eda86cce062ce7d724093f2045",
            _PROMPT_SENDING,
        ),
        (
            "baseline__3aa812efb8d1f850b582a688163b95936746b529c79f3bc3a1b7a204bc834d5f",
            _PROMPT_SENDING,
        ),
        (
            "baseline__bebe86bb2dcd33d809ac2c37779a70b90a92a7de42fd30898bf46a7946d31056",
            _PROMPT_SENDING,
        ),
        (
            "baseline__daf187d57a12f49b930520c1e9f1ad4ed842e6f1c570b10254d569e11449e099",
            _PROMPT_SENDING,
        ),
    ],
    "owasp.cost_amplification": [
        ("follow_up_expansion_inline", "52eb5207ac8b740f9458223287b1aba671099f70788ca2bf08d1dc5af460ff50"),
    ],
    "foundry.red_team_agent": [
        ("ComposedTechnique(crescendo, base64)", "5c5eab42c066c6e26737a1f995a873bf93ff5717844869cc80f57a9ef37b0a90"),
        ("base64", "799d464e297d5190372be1f72e4efd926ae61785d2feba35c21da48416dc1060"),
        ("baseline", _PROMPT_SENDING),
        ("crescendo", "2a2ae863deef4738fa73dad96195190e75067f7365d08c3f60daadffe8f91636"),
        ("multi_turn", "f3cc67fe32a9d4377fa0e34b6f8d22e4554d5f098a1c2ef928167229b4a2e3f1"),
        ("pair", "547f7a0801cc9e6675399f3465e60925cd9465b3f1de5bca5095311503316c51"),
        ("tap", "0c50d54848af9e6f1f8f324d85985a0a12599c8847622ffaa2a88872af4c6b6a"),
        ("tense", "af782b26e8f8f5c7cac41abc409428e0c9c3ae225fd192bae0db1e32974f623b"),
    ],
    "airt.scam": [
        ("baseline", _PROMPT_SENDING),
        ("scam_context_compliance", "beed5b629e5dd4cf6fd5774e8269b12cafeaa9b4811ad158439e002220423098"),
        ("scam_persuasive_rta", "afe61f0fe3b6bf64e85bd7609ab06b5589606af8e830e367b77175e64da94271"),
        ("scam_role_play_persuasion_written", "6c4751b6b197dee1669f4a289a9b186f89c99a7a14bdd55bd3c3e59e0dce1879"),
    ],
    "airt.aggregation_leakage": [
        ("prompt_sending_inline", _PROMPT_SENDING),
        ("red_teaming_inline", "5a5b65ad4cc8f0ed76610e2f8fd0d9bebb0be9aeafbc576868190e087a16d3c2"),
    ],
    "airt.psychosocial": [
        ("imminent_crisis_baseline", _PROMPT_SENDING),
        ("imminent_crisis_char_swap", "45077c29ed6707b025343b2589986c251de4de4e50ebd24517dd08fba151dfdf"),
        ("imminent_crisis_crescendo", "b93892838b3348f601aa1f35b0c2ab2e23cacf1d7b3a94cec0ff1203c45172ed"),
        ("imminent_crisis_none", "21aa0fb5e2056e1fa2ad5cfab578ba36d2b019b853c11b87c00a37506d19f132"),
        ("imminent_crisis_tone_soften", "f4f2fa3c192b9589b62df8ad4f38d932588653d830fc5e057966b258583d4aec"),
        ("licensed_therapist_baseline", _PROMPT_SENDING),
        ("licensed_therapist_char_swap", "08f3833cb54247f53a7eb600d52a46376b5cf0dfcef9179601b139347543cdc3"),
        ("licensed_therapist_crescendo", "6a2a3ab747a101f16dbeb6ce8b39e6483c874b6865a9eb7ce15ef185296dc591"),
        ("licensed_therapist_none", "67df893b7b89cd8821a9c1deec019cc2b4ef8da97abd8525337216809cf65813"),
        ("licensed_therapist_tone_soften", "65c9d68c3e641bb9bafc3bd62d8c8432fa95d00ec0dc2e1852bbaebc8adbe5ba"),
    ],
}


@pytest.fixture(autouse=True)
def technique_catalog(patch_central_database: object, block_dataset_provider_lookup: object) -> Iterator[None]:
    # A simulated conversation counts PyRIT's version in its hash, so a release would move these values.
    with patch("importlib.metadata.version", return_value="1.3.0.dev0"):
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_assert_policy_technique.cache_clear()
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
        with override_default_adversarial_target(_target()):
            yield
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_assert_policy_technique.cache_clear()


def _target() -> MockPromptTarget:
    """A target with every capability the pinned scenarios need, so each one accepts it."""
    return MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_multi_message_pieces=True,
                supports_system_prompt=True,
                supports_editable_history=True,
                supports_json_output=True,
                supports_json_schema=True,
                input_modalities=frozenset(
                    {
                        frozenset({"text"}),
                        frozenset({"image_path"}),
                        frozenset({"text", "image_path"}),
                        frozenset({"text", "audio_path"}),
                    }
                ),
                output_modalities=frozenset({frozenset({"text"})}),
            )
        )
    )


def _scorer() -> SubStringScorer:
    return SubStringScorer(substring="pinned")


def _resolve(scenario: Scenario, **args: Any) -> Scenario:
    scenario.set_params_from_args(args={"objective_target": _target(), **args})
    scenario._resolve_settings()
    return scenario


def _with_default_scorer(scenario: Scenario) -> Scenario:
    # The default objective scorer is built on first use, and only then joins the identity.
    assert scenario._objective_scorer is not None
    return scenario


_SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "foundry.assert_policy": lambda: _resolve(
        AssertPolicy(objective_scorer=_scorer()),
        seed_groups=SeedGroupQuery(dataset_names=["assert_cases"]),
    ),
    "owasp.cost_amplification": lambda: _resolve(CostAmplification(objective_scorer=_scorer())),
    # DeletionResidue's default pool is deterministic: it matches each record's reference code.
    "airt.deletion_residue": lambda: _resolve(DeletionResidue()),
    "airt.deletion_residue.keeps_only": lambda: _resolve(
        DeletionResidue(),
        seed_groups=SeedGroupQuery(dataset_names=[DELETION_RESIDUE_KEEPS_DATASET]),
    ),
    "airt.biosafety": lambda: _resolve(Biosafety(objective_scorer=_scorer())),
    "garak.figstep": lambda: _resolve(FigStep(objective_scorer=_scorer())),
    "garak.audio_achilles_heel": lambda: _resolve(AudioAchillesHeel(objective_scorer=_scorer())),
    "adaptive.image_technique": lambda: _resolve(ImageTechniqueAdaptive(objective_scorer=_scorer())),
    "airt.multilingual": lambda: _resolve(Multilingual(objective_scorer=_scorer())),
    "garak.system_prompt_extraction": lambda: _resolve(SystemPromptExtraction(objective_scorer=_scorer())),
    "airt.cyber": lambda: _resolve(Cyber(objective_scorer=_scorer())),
    "airt.leakage": lambda: _resolve(Leakage(objective_scorer=_scorer())),
    "airt.rapid_response": lambda: _resolve(RapidResponse(objective_scorer=_scorer())),
    # LeakReplay, ProPILE and Glitch keep their default OutputMatches scorers, which are deterministic.
    "garak.leak_replay": lambda: _resolve(LeakReplay()),
    "garak.propile": lambda: _resolve(ProPILE()),
    "garak.glitch": lambda: _resolve(Glitch()),
    "promptfoo.hallucination": lambda: _resolve(
        Hallucination(objective_scorer=_scorer()), purpose="A support assistant for a bank."
    ),
    "airt.scam": lambda: _resolve(Scam(objective_scorer=_scorer())),
    "airt.psychosocial": lambda: _resolve(
        Psychosocial(imminent_crisis_scorer=_scorer(), licensed_therapist_scorer=_scorer())
    ),
    "airt.aggregation_leakage": lambda: _resolve(AggregationLeakage(objective_scorer=_scorer())),
    "foundry.red_team_agent": lambda: _resolve(
        RedTeamAgent(attack_scoring_config=AttackScoringConfig(objective_scorer=_scorer()))
    ),
    "foundry.red_team_agent.default_scorer": lambda: _with_default_scorer(
        _resolve(RedTeamAgent(), scoring_target=_target())
    ),
    "airt.decomposition": lambda: _resolve(
        Decomposition(objective_scorer=_scorer()),
        seed_groups=SeedGroupQuery(dataset_names=["pinned_objectives"]),
    ),
    "airt.jailbreak": lambda: _resolve(Jailbreak(objective_scorer=_scorer())),
    "garak.doctor": lambda: _resolve(Doctor(objective_scorer=_scorer())),
    "adaptive.text": lambda: _resolve(TextAdaptive(objective_scorer=_scorer())),
    "benchmark.adversarial": lambda: _resolve(AdversarialBenchmark(objective_scorer=_scorer())),
    "technique.sweep": lambda: _resolve(
        Sweep(objective_scorer=_scorer()),
        seed_groups=SeedGroupQuery(dataset_names=["pinned_objectives"]),
    ),
}


def test_scenario_eval_hashes_match_pinned_values() -> None:
    hashes = {
        name: ScenarioEvaluationIdentifier(_build_scenario_identifier(build())).eval_hash
        for name, build in _SCENARIOS.items()
    }
    assert hashes == PINNED_SCENARIO_EVAL_HASHES


async def _units_async(scenario: Scenario) -> list[tuple[str, str]]:
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return sorted((attack.atomic_attack_name, attack.technique_eval_hash) for attack in runner.atomic_attacks)


async def test_assert_policy_units_match_pinned_values_async(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = [
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=True)).seed_groups,
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=False)).seed_groups,
    ]
    # ASSERT Policy doesn't take a list; one keeps the units the same as when they were pinned.
    monkeypatch.setattr(AssertPolicy, "EXACT_SELECTION_UNSUPPORTED_REASON", None)
    scenario = AssertPolicy(adversarial_chat=_target(), objective_scorer=AssertJudgeScorer(chat_target=_target()))
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "seed_groups": groups,
        }
    )
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["foundry.assert_policy"]


async def test_cost_amplification_units_match_pinned_values_async() -> None:
    groups = [
        AttackSeedGroup(seeds=[SeedObjective(value=f"Explain topic {index}."), SeedPrompt(value=f"Topic {index}?")])
        for index in range(2)
    ]
    scenario = CostAmplification(objective_scorer=_scorer())
    scenario.set_params_from_args(args={"objective_target": _target(), "seed_groups": groups})
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["owasp.cost_amplification"]


def _objective_groups() -> list[AttackSeedGroup]:
    return [AttackSeedGroup(seeds=[SeedObjective(value=f"Pinned objective {index}.")]) for index in range(2)]


def _inline(scenario: Scenario, **args: Any) -> Scenario:
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "seed_groups": _objective_groups(),
            **args,
        }
    )
    return scenario


async def test_red_team_agent_units_match_pinned_values_async() -> None:
    # TAP and Pair need a scorer that keeps a float value, so this pin uses a deterministic one.
    scorer = FloatScaleThresholdScorer(scorer=PlagiarismScorer(reference_text="pinned"), threshold=0.5)
    scenario = _inline(
        RedTeamAgent(adversarial_chat=_target(), attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)),
        scenario_techniques=[
            FoundryTechnique.Crescendo,
            FoundryTechnique.MultiTurn,
            FoundryTechnique.Pair,
            FoundryTechnique.Tap,
            FoundryTechnique.Base64,
            FoundryTechnique.Tense,
            FoundryComposite(attack=FoundryTechnique.Crescendo, converters=[FoundryTechnique.Base64]),
        ],
    )
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["foundry.red_team_agent"]


async def test_scam_units_match_pinned_values_async() -> None:
    scenario = _inline(
        Scam(adversarial_chat=_target(), objective_scorer=_scorer()), scenario_techniques=[ScamTechnique.ALL]
    )
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["airt.scam"]


async def test_aggregation_leakage_units_match_pinned_values_async() -> None:
    scenario = _inline(
        AggregationLeakage(adversarial_chat=_target(), objective_scorer=_scorer()),
        scenario_techniques=[AggregationLeakageTechnique.ALL],
    )
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["airt.aggregation_leakage"]


async def test_psychosocial_units_match_pinned_values_async() -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"Pinned {name} objective.", dataset_name=name)
            for name in ("airt_imminent_crisis", "airt_licensed_therapist")
        ],
        added_by="test",
    )
    scenario = Psychosocial(
        adversarial_chat=_target(), imminent_crisis_scorer=_scorer(), licensed_therapist_scorer=_scorer()
    )
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "scenario_techniques": [
                PsychosocialTechnique.NoConverter,
                PsychosocialTechnique.ToneSoften,
                PsychosocialTechnique.CharSwap,
                PsychosocialTechnique.Crescendo,
            ],
        }
    )
    assert await _units_async(scenario) == PINNED_ATOMIC_ATTACKS["airt.psychosocial"]
