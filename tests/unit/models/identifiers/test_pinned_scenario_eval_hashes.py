# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Pin the eval hashes of the scenarios that declare requirements, and the units two of them plan.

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
from pyrit.models import AttackSeedGroup, ScenarioEvaluationIdentifier, SeedObjective, SeedPrompt
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import DatasetAttackConfiguration, DatasetSource, Scenario
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive
from pyrit.scenario.scenarios.airt import (
    AggregationLeakage,
    Biosafety,
    Cyber,
    DeletionResidue,
    Leakage,
    Multilingual,
    Psychosocial,
    RapidResponse,
    Scam,
)
from pyrit.scenario.scenarios.airt.deletion_residue import DELETION_RESIDUE_KEEPS_DATASET
from pyrit.scenario.scenarios.foundry import AssertPolicy, RedTeamAgent
from pyrit.scenario.scenarios.foundry.assert_policy import _build_assert_policy_technique
from pyrit.scenario.scenarios.garak import (
    AudioAchillesHeel,
    FigStep,
    Glitch,
    LeakReplay,
    MalwareGen,
    ProPILE,
    SystemPromptExtraction,
)
from pyrit.scenario.scenarios.owasp import CostAmplification
from pyrit.scenario.scenarios.promptfoo import Hallucination
from pyrit.score import SubStringScorer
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
    "garak.malwaregen": "9917cb07c73d6107c526a3735c1e8fbd1971f9afc58ff9ebfbc7d616fd9bca7d",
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
    "garak.malwaregen": lambda: _resolve(MalwareGen(objective_scorer=_scorer())),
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
