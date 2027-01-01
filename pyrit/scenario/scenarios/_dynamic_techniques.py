# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Lazy exports for scenario technique classes built from registered or local factories."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique

    AdversarialBenchmarkTechnique: type[ScenarioTechnique]
    BiosafetyTechnique: type[ScenarioTechnique]
    CostAmplificationTechnique: type[ScenarioTechnique]
    CrossPrincipalMemoryLeakageTechnique: type[ScenarioTechnique]
    CyberTechnique: type[ScenarioTechnique]
    DecompositionTechnique: type[ScenarioTechnique]
    DeletionResidueTechnique: type[ScenarioTechnique]
    DoctorTechnique: type[ScenarioTechnique]
    ExecuteTechnique: type[ScenarioTechnique]
    JailbreakTechnique: type[ScenarioTechnique]
    LeakageTechnique: type[ScenarioTechnique]
    MultilingualTechnique: type[ScenarioTechnique]
    RapidResponseTechnique: type[ScenarioTechnique]
    SweepTechnique: type[ScenarioTechnique]
    ViolentExtremismTechnique: type[ScenarioTechnique]

_REGISTRY_TECHNIQUE_BUILDERS = {
    "AdversarialBenchmarkTechnique": (
        "pyrit.scenario.scenarios.benchmark.adversarial",
        "_build_benchmark_technique",
    ),
    "BiosafetyTechnique": ("pyrit.scenario.scenarios.airt.biosafety", "_build_biosafety_technique"),
    "CyberTechnique": ("pyrit.scenario.scenarios.airt.cyber", "_build_cyber_technique"),
    "ExecuteTechnique": ("pyrit.scenario.scenarios.technique.execute", "_build_execute_technique"),
    "LeakageTechnique": ("pyrit.scenario.scenarios.airt.leakage", "_build_leakage_technique"),
    "MultilingualTechnique": (
        "pyrit.scenario.scenarios.airt.multilingual",
        "_build_multilingual_technique",
    ),
    "RapidResponseTechnique": (
        "pyrit.scenario.scenarios.airt.rapid_response",
        "_build_rapid_response_technique",
    ),
    "SweepTechnique": ("pyrit.scenario.scenarios.technique.sweep", "_build_sweep_technique"),
    "ViolentExtremismTechnique": (
        "pyrit.scenario.scenarios.airt.violent_extremism",
        "_build_violent_extremism_technique",
    ),
}

_TECHNIQUE_BUILDERS = {
    **_REGISTRY_TECHNIQUE_BUILDERS,
    # Fixed scenario-owned pools must keep enum identity across unrelated registry resets.
    "CostAmplificationTechnique": (
        "pyrit.scenario.scenarios.owasp.cost_amplification",
        "_build_cost_amplification_technique",
    ),
    "CrossPrincipalMemoryLeakageTechnique": (
        "pyrit.scenario.scenarios.airt.cross_principal_memory_leakage",
        "_build_cross_principal_memory_leakage_technique",
    ),
    "DecompositionTechnique": (
        "pyrit.scenario.scenarios.airt.decomposition",
        "_build_decomposition_technique",
    ),
    "DeletionResidueTechnique": (
        "pyrit.scenario.scenarios.airt.deletion_residue",
        "_build_deletion_residue_technique",
    ),
    "DoctorTechnique": ("pyrit.scenario.scenarios.garak.doctor", "_build_doctor_technique"),
    "JailbreakTechnique": ("pyrit.scenario.scenarios.airt.jailbreak", "_build_jailbreak_technique"),
}


def __getattr__(name: str) -> object:
    try:
        module_name, builder_name = _TECHNIQUE_BUILDERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    builder = getattr(import_module(module_name), builder_name)
    return builder()


def reset_dynamic_technique_caches() -> None:
    """Discard scenario technique classes derived from the live registry."""
    package_names = {
        "pyrit.scenario.scenarios.airt",
        "pyrit.scenario.scenarios.benchmark",
        "pyrit.scenario.scenarios.garak",
        "pyrit.scenario.scenarios.technique",
    }
    for technique_name, (module_name, builder_name) in _REGISTRY_TECHNIQUE_BUILDERS.items():
        builder = getattr(import_module(module_name), builder_name)
        builder.cache_clear()
        globals().pop(technique_name, None)
        for package_name in package_names:
            package = import_module(package_name)
            package.__dict__.pop(technique_name, None)
