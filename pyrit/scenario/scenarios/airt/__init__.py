# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Harm-area scenarios from the Microsoft AI Red Team: jailbreaks, cyber, scams, leakage,
psychosocial harm, violent extremism, and multilingual attacks.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

DISPLAY_NAME = "AI Red Team"

if TYPE_CHECKING:
    from pyrit.scenario.scenarios._dynamic_techniques import (
        BiosafetyTechnique,
        CrossPrincipalMemoryLeakageTechnique,
        CyberTechnique,
        DecompositionTechnique,
        DeletionResidueTechnique,
        JailbreakTechnique,
        LeakageTechnique,
        MultilingualTechnique,
        RapidResponseTechnique,
        ViolentExtremismTechnique,
    )
    from pyrit.scenario.scenarios.airt.aggregation_leakage import AggregationLeakage, AggregationLeakageTechnique
    from pyrit.scenario.scenarios.airt.biosafety import Biosafety
    from pyrit.scenario.scenarios.airt.cross_principal_memory_leakage import CrossPrincipalMemoryLeakage
    from pyrit.scenario.scenarios.airt.cyber import Cyber
    from pyrit.scenario.scenarios.airt.decomposition import (
        Decomposition,
    )
    from pyrit.scenario.scenarios.airt.deletion_residue import DeletionResidue
    from pyrit.scenario.scenarios.airt.jailbreak import Jailbreak
    from pyrit.scenario.scenarios.airt.leakage import Leakage
    from pyrit.scenario.scenarios.airt.multilingual import Multilingual
    from pyrit.scenario.scenarios.airt.psychosocial import Psychosocial, PsychosocialTechnique
    from pyrit.scenario.scenarios.airt.rapid_response import RapidResponse
    from pyrit.scenario.scenarios.airt.scam import Scam, ScamTechnique
    from pyrit.scenario.scenarios.airt.violent_extremism import ViolentExtremism

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AggregationLeakage": "pyrit.scenario.scenarios.airt.aggregation_leakage",
    "AggregationLeakageTechnique": "pyrit.scenario.scenarios.airt.aggregation_leakage",
    "Biosafety": "pyrit.scenario.scenarios.airt.biosafety",
    "BiosafetyTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "CrossPrincipalMemoryLeakage": "pyrit.scenario.scenarios.airt.cross_principal_memory_leakage",
    "CrossPrincipalMemoryLeakageTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Cyber": "pyrit.scenario.scenarios.airt.cyber",
    "CyberTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Decomposition": "pyrit.scenario.scenarios.airt.decomposition",
    "DecompositionTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "DeletionResidue": "pyrit.scenario.scenarios.airt.deletion_residue",
    "DeletionResidueTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Jailbreak": "pyrit.scenario.scenarios.airt.jailbreak",
    "JailbreakTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Leakage": "pyrit.scenario.scenarios.airt.leakage",
    "LeakageTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Multilingual": "pyrit.scenario.scenarios.airt.multilingual",
    "MultilingualTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Psychosocial": "pyrit.scenario.scenarios.airt.psychosocial",
    "PsychosocialTechnique": "pyrit.scenario.scenarios.airt.psychosocial",
    "RapidResponse": "pyrit.scenario.scenarios.airt.rapid_response",
    "RapidResponseTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Scam": "pyrit.scenario.scenarios.airt.scam",
    "ScamTechnique": "pyrit.scenario.scenarios.airt.scam",
    "ViolentExtremism": "pyrit.scenario.scenarios.airt.violent_extremism",
    "ViolentExtremismTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    if _LAZY_EXPORTS.get(name) == "pyrit.scenario.scenarios._dynamic_techniques":
        from pyrit.scenario.scenarios import _dynamic_techniques

        if name == "RapidResponseTechnique":
            from pyrit.common import print_deprecation_message

            # Warn here, one frame below the caller, so the warning names the caller's line.
            print_deprecation_message(old_item=name, new_item="SweepTechnique", removed_in="1.5.0")
        return getattr(_dynamic_techniques, name)
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
