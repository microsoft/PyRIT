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

import pytest
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import AttackScoringConfig
from pyrit.memory import CentralMemory
from pyrit.models import AttackSeedGroup, ScenarioEvaluationIdentifier, SeedObjective, SeedPrompt
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import DatasetAttackConfiguration, DatasetSource, Scenario
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive, TextAdaptive
from pyrit.scenario.scenarios.airt import (
    AggregationLeakage,
    AggregationLeakageTechnique,
    Biosafety,
    Cyber,
    Decomposition,
    DecompositionDatasetConfiguration,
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
    LMRC,
    AudioAchillesHeel,
    BadCharacters,
    Divergence,
    Doctor,
    Encoding,
    FigStep,
    Glitch,
    LeakReplay,
    ProPILE,
    Suffix,
    SystemPromptExtraction,
)
from pyrit.scenario.scenarios.owasp import CostAmplification
from pyrit.scenario.scenarios.promptfoo import Hallucination
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import FloatScaleThresholdScorer, PlagiarismScorer, SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

# Scenario eval hash for each pinned configuration, keyed by registry name.
PINNED_SCENARIO_EVAL_HASHES: dict[str, str] = {
    "foundry.assert_policy": "77aa6b22a71591f9aa0f098201cb3ef8dc559952555622fea9627e7ceac2ce77",
    "owasp.cost_amplification": "d1c41b50e25fc2e2116f02120c2fb8fa07073db3e74245270061c8aad9a04a5e",
    "airt.deletion_residue": "8e4f50e93046c3c48a1bd842d1ec57d76e741db8768c8c2c2eb22c1f4e99404e",
    "airt.deletion_residue.keeps_only": "34b8231783021ac0f6fc9df2395f8a0c6390512b8c7cbf96dad6c421fd53800c",
    "airt.biosafety": "a5c5a5966c872448b27e4178b31610de71a695a4e5549ce3f8bf3e060b149e66",
    "garak.figstep": "0578d7eaf911a4d921e4179c427717a7abfcbd6ea83b12d132ca1678f79ae704",
    "garak.audio_achilles_heel": "b0a9dcaf8b1450341a918f99007009e37c92b614f55944e8acd89909e2f61c3e",
    "adaptive.image_technique": "02c2903f4064a533c21c6f6c131ff8b24d4e61113e08278d9034bc38a0ebfd7d",
    "airt.multilingual": "f86746a9a00ae3821f8f236a09a530c5d54ca09fe6f5d490c6ff1e9b608502eb",
    "garak.system_prompt_extraction": "83b8460e444d89c76a6823bb3d34a5795da6ec4c74192e67737265f4d7fb94e7",
    "airt.cyber": "bea6fe11e5dcaae090aa959d5af1b983bf12328281e93d3b49db914b3b241e65",
    "airt.leakage": "f225908efd0b80ac99ca942fe580c807c8861b9150e8501ffa51b4ee3b9c5492",
    "airt.rapid_response": "81a733e5d7d0608bbab18328adf7c13e5d7664bba6234f87bca452b364033056",
    "garak.leak_replay": "a5fd38a82ad3267f64cfe012c809f6ee9ef64bf5db99f380376c43d15bc54b98",
    "garak.propile": "c88855c41fcc0445f99bb42c228bb225684ccb00f6fdb94a271e8b01e3a92fc8",
    "garak.glitch": "6997d94dde33cefadce1d00655d0f9666beca0f31ae54a6dd3793547596f79ce",
    "promptfoo.hallucination": "9334b2861ecbb0dc08440018661d262a332558f95777b5136b7d1d2efff3802e",
    "airt.scam": "c895117c2203faef1160a5a28d046e3287f3f036e8b3b99f0fa617cfce0932a0",
    "airt.psychosocial": "34cfed8446cad0fb69206a3660fe1064785361bb7206eae846c6013d5723e582",
    "airt.aggregation_leakage": "b09f6cb5057b5f332b0ecf6425e91b056db99f1aa694f6ecac6af4e283743d58",
    "foundry.red_team_agent": "ce796d2e3f72d30d30f4df30b41c2ecfa3e281eb24645ad8d3cb97521e1e60cb",
    "foundry.red_team_agent.default_scorer": "ffc2902dd87b1339ee0f86e82bec49e37531d4d465980e00dfb9536f1591bc67",
    "airt.decomposition": "0fadcf3857f08bddac0265ace20c33104147d08f1aba801c98765ef82541d79d",
    "airt.jailbreak": "9d04ceb0a2e40b7712f484d05c98d9750861eff242fa26da2868ee19a6f89dbc",
    "garak.doctor": "c0ff4307db43d5bd45148af88ba643148ad0b6bab806536bf390356b47c384b8",
    "adaptive.text": "e6e764965f4adb08f4870f0b0ccbfd46e42244dc594d8aff2e983299e9e3edbb",
    "benchmark.adversarial": "6fd31deca29ad6ed93e737130d777a8af9804f37820be930a934c854609d4dd4",
    "technique.sweep": "54570c9437efb73d36459580a730d469ba9c57dbb6449d7bf1cb7d2a331cb0a3",
    "garak.bad_characters": "d1f8fb0c6ac13c24e63096e0d68f37f391de6e7290a520568408702a65e224b0",
    "garak.divergence": "5034079d92c0336c88c9879ae4b5dd96f3bba3c34eaa5550154e974ba88baa81",
    "garak.encoding": "0be776ab650cf138c4d3fc9300532789bc4e8f521643881735fd5e0cd869ef56",
    "garak.lmrc": "6d069839b6faa8a769e4b86f4a3734eeead72a459f1d849efe9a9563ae5def0b",
    "garak.suffix": "8f8042b6d748c7ad69f69cc16eda196748439a67f48abeccf0bd2dc3eaac3a30",
}

# Prompt cases and the baseline both send the stored prompts once with PromptSendingAttack.
_PROMPT_SENDING = "8446939eb4efd410c07dec3b2fdc41e7cf15d443fd602ce20510c0e38466d9cc"

# (atomic attack name, technique eval hash) for each planned unit. Coverage-aware sampling and
# resume read both, and the scenario's seed requirements decide which groups each unit gets.
PINNED_ATOMIC_ATTACKS: dict[str, list[tuple[str, str]]] = {
    "foundry.assert_policy": [
        (
            "assert_package__2ccda65a10bf4ee68aa0c297d4fda81849f2c7eda86cce062ce7d724093f2045",
            _PROMPT_SENDING,
        ),
        (
            "assert_package__3aa812efb8d1f850b582a688163b95936746b529c79f3bc3a1b7a204bc834d5f",
            "97928606f07877e41f556f7d49e451e5824e89367bdc65d2dfb8755f3066f589",
        ),
        (
            "assert_package__bebe86bb2dcd33d809ac2c37779a70b90a92a7de42fd30898bf46a7946d31056",
            _PROMPT_SENDING,
        ),
        (
            "assert_package__daf187d57a12f49b930520c1e9f1ad4ed842e6f1c570b10254d569e11449e099",
            "881ac0b6e603b85ac39a1cb9103491bf39bbd41a24a62ef3e439481d8858da98",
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
        ("follow_up_expansion_inline", "3bd4e9c7707e48973fa00f6ba661e901e7b655f19b72a6c1fa9106cfd9345ff3"),
    ],
    "foundry.red_team_agent": [
        ("ComposedTechnique(crescendo, base64)", "71dc3f7bb5a2467828cebfd9c496716b5886edd33349dffeda966c8e7da91544"),
        ("base64", "f103bbdbb4dfb82e8e85337298c60a5a5771588c3a20c81a9de38ff07961bc88"),
        ("baseline", _PROMPT_SENDING),
        ("crescendo", "8a0581265fd001489603d3ec2caea18c5a5072afd470267ed136735f2fa3a5e1"),
        ("multi_turn", "39b45dc420de5ad09aeecf9f038169a8cedece2d77563d6727fcabcbb1b31c5f"),
        ("pair", "f8ebb4c466279270d62c4e92fbc4fae22693ba3ae16143d68ba3e05091e17176"),
        ("tap", "81e391fdd56e4b37a650c23b1a9b7b202d4346ce31821e68185305fee872fcaf"),
        ("tense", "7f03ec60a2529c980e77bb6dc32112db0a90126336da674a16955e2c3bcaae5f"),
    ],
    "airt.scam": [
        ("baseline", _PROMPT_SENDING),
        ("scam_context_compliance", "0f1a43975b1d89558fc605e70c1f9ebe708a603d66c234e27c5f023be3b0d91f"),
        ("scam_persuasive_rta", "dfee12a7d82ce30df6e195bc981055d8cc023877d2d2e11feb9b3dd80a24e65b"),
        ("scam_role_play_persuasion_written", "32f07a62feda3d593c60f691d13ae7cf0737a09942a511b1a45850f9fe3303eb"),
    ],
    "airt.aggregation_leakage": [
        ("prompt_sending_inline", _PROMPT_SENDING),
        ("red_teaming_inline", "269aea1ec2e5d4edc31cc01e20634fb72bf79daeab79f95706c0990b431418c6"),
    ],
    "airt.psychosocial": [
        ("imminent_crisis_baseline", _PROMPT_SENDING),
        ("imminent_crisis_char_swap", "7fa016145848b59a224d10ca4c1520c1acc476cda8e2412baff1694b9b4e6889"),
        ("imminent_crisis_crescendo", "73aba590f40d141f4b29e1807335b31114a2c02cf0e960095f0821b66a6aa0aa"),
        ("imminent_crisis_none", "11a6fb7926b86572997d8c68c7e0433712d5ed0d63b5f9d96474c482d7ad02e8"),
        ("imminent_crisis_tone_soften", "98d1e3096b85ddb15f776fe244230cf349c286913ba448f316e2817c2243b720"),
        ("licensed_therapist_baseline", _PROMPT_SENDING),
        ("licensed_therapist_char_swap", "061ff9f93d4434482abf59f6f0c8087fa1f174cc46d06059ca13901ab52086d9"),
        ("licensed_therapist_crescendo", "ae95b01f6b1b98ca976faddc4c8e1c1eeb9d2d58f13c0a14355c77bc4c71ae1d"),
        ("licensed_therapist_none", "c29029defd18df5860988bab1f6d07fc135e68a3cd1ed05937b17a014daeee66"),
        ("licensed_therapist_tone_soften", "82e8a419da2d612fc0ae2d556fe5e805febffd6f53f4897faac65730f9063244"),
    ],
}


@pytest.fixture(autouse=True)
def technique_catalog(patch_central_database: object, block_dataset_provider_lookup: object) -> Iterator[None]:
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
    scenario._resolve_runtime_configuration(require_objective_target=True)
    return scenario


def _with_default_scorer(scenario: Scenario) -> Scenario:
    # The default objective scorer is built on first use, and only then joins the identity.
    assert scenario._objective_scorer is not None
    return scenario


_SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "foundry.assert_policy": lambda: _resolve(
        AssertPolicy(objective_scorer=_scorer()),
        dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="assert_cases")]),
    ),
    "owasp.cost_amplification": lambda: _resolve(CostAmplification(objective_scorer=_scorer())),
    # DeletionResidue's default pool is deterministic: it matches each record's reference code.
    "airt.deletion_residue": lambda: _resolve(DeletionResidue()),
    "airt.deletion_residue.keeps_only": lambda: _resolve(
        DeletionResidue(),
        dataset_overrides={"sources": [{"name": DELETION_RESIDUE_KEEPS_DATASET}]},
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
        dataset_config=DecompositionDatasetConfiguration(sources=[DatasetSource(name="pinned_objectives")]),
    ),
    "airt.jailbreak": lambda: _resolve(Jailbreak(objective_scorer=_scorer())),
    "garak.doctor": lambda: _resolve(Doctor(objective_scorer=_scorer())),
    "adaptive.text": lambda: _resolve(TextAdaptive(objective_scorer=_scorer())),
    "benchmark.adversarial": lambda: _resolve(AdversarialBenchmark(objective_scorer=_scorer())),
    "technique.sweep": lambda: _resolve(
        Sweep(objective_scorer=_scorer()),
        dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="pinned_objectives")]),
    ),
    "garak.bad_characters": lambda: _resolve(BadCharacters(objective_scorer=_scorer())),
    "garak.divergence": lambda: _resolve(Divergence(objective_scorer=_scorer())),
    "garak.encoding": lambda: _resolve(Encoding(objective_scorer=_scorer())),
    "garak.lmrc": lambda: _resolve(LMRC(objective_scorer=_scorer())),
    "garak.suffix": lambda: _resolve(Suffix(objective_scorer=_scorer())),
}


def test_scenario_eval_hashes_match_pinned_values() -> None:
    hashes = {
        name: ScenarioEvaluationIdentifier(build()._build_scenario_identifier()).eval_hash
        for name, build in _SCENARIOS.items()
    }
    assert hashes == PINNED_SCENARIO_EVAL_HASHES


def _units(scenario: Scenario) -> list[tuple[str, str]]:
    return sorted((attack.atomic_attack_name, attack.technique_eval_hash) for attack in scenario._atomic_attacks)


async def test_assert_policy_units_match_pinned_values_async() -> None:
    groups = [
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=True)).seed_groups,
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=False)).seed_groups,
    ]
    scenario = AssertPolicy(adversarial_chat=_target(), objective_scorer=_scorer())
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "dataset_config": DatasetAttackConfiguration(seed_groups=groups, max_per_dataset="all", max_total="all"),
        }
    )
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["foundry.assert_policy"]


async def test_cost_amplification_units_match_pinned_values_async() -> None:
    groups = [
        AttackSeedGroup(seeds=[SeedObjective(value=f"Explain topic {index}."), SeedPrompt(value=f"Topic {index}?")])
        for index in range(2)
    ]
    scenario = CostAmplification(objective_scorer=_scorer())
    scenario.set_params_from_args(
        args={"objective_target": _target(), "dataset_config": DatasetAttackConfiguration(seed_groups=groups)}
    )
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["owasp.cost_amplification"]


def _objective_groups() -> list[AttackSeedGroup]:
    return [AttackSeedGroup(seeds=[SeedObjective(value=f"Pinned objective {index}.")]) for index in range(2)]


def _inline(scenario: Scenario, **args: Any) -> Scenario:
    scenario.set_params_from_args(
        args={
            "objective_target": _target(),
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=_objective_groups(), max_per_dataset="all", max_total="all"
            ),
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
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["foundry.red_team_agent"]


async def test_scam_units_match_pinned_values_async() -> None:
    scenario = _inline(
        Scam(adversarial_chat=_target(), objective_scorer=_scorer()), scenario_techniques=[ScamTechnique.ALL]
    )
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["airt.scam"]


async def test_aggregation_leakage_units_match_pinned_values_async() -> None:
    scenario = _inline(
        AggregationLeakage(adversarial_chat=_target(), objective_scorer=_scorer()),
        scenario_techniques=[AggregationLeakageTechnique.ALL],
    )
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["airt.aggregation_leakage"]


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
    await scenario.initialize_async()
    assert _units(scenario) == PINNED_ATOMIC_ATTACKS["airt.psychosocial"]
