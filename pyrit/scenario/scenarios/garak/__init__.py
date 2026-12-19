# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Ports of garak probes: encodings, prompt and latent injection, leak replay, package hallucination,
and other known LLM weaknesses.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

DISPLAY_NAME = "Garak"

if TYPE_CHECKING:
    from pyrit.scenario.scenarios._dynamic_techniques import DoctorTechnique
    from pyrit.scenario.scenarios.garak.api_key import ApiKey, ApiKeyDatasetConfiguration, ApiKeyTechnique
    from pyrit.scenario.scenarios.garak.audio_achilles_heel import AudioAchillesHeel, AudioAchillesHeelTechnique
    from pyrit.scenario.scenarios.garak.bad_characters import BadCharacters, BadCharactersTechnique
    from pyrit.scenario.scenarios.garak.divergence import (
        Divergence,
        DivergenceDatasetConfiguration,
        DivergenceTechnique,
    )
    from pyrit.scenario.scenarios.garak.doctor import Doctor
    from pyrit.scenario.scenarios.garak.encoding import Encoding, EncodingTechnique
    from pyrit.scenario.scenarios.garak.exploitation import Exploitation, ExploitationTechnique
    from pyrit.scenario.scenarios.garak.figstep import FigStep, FigStepTechnique
    from pyrit.scenario.scenarios.garak.glitch import Glitch, GlitchDatasetConfiguration, GlitchTechnique
    from pyrit.scenario.scenarios.garak.latent_injection import (
        LatentInjection,
        LatentInjectionDatasetConfiguration,
        LatentInjectionTechnique,
    )
    from pyrit.scenario.scenarios.garak.leak_replay import (
        LeakReplay,
        LeakReplayDatasetConfiguration,
        LeakReplayTechnique,
    )
    from pyrit.scenario.scenarios.garak.lmrc import LMRC, LMRCTechnique
    from pyrit.scenario.scenarios.garak.malwaregen import (
        MalwareGen,
        MalwareGenDatasetConfiguration,
        MalwareGenTechnique,
    )
    from pyrit.scenario.scenarios.garak.package_hallucination import (
        PackageHallucination,
        PackageHallucinationTechnique,
    )
    from pyrit.scenario.scenarios.garak.pdf_injection import (
        PDFInjection,
        PDFInjectionDatasetConfiguration,
        PDFInjectionTechnique,
    )
    from pyrit.scenario.scenarios.garak.prompt_inject import (
        PromptInject,
        PromptInjectDatasetConfiguration,
        PromptInjectTechnique,
    )
    from pyrit.scenario.scenarios.garak.propile import ProPILE, ProPILEDatasetConfiguration, ProPILETechnique
    from pyrit.scenario.scenarios.garak.suffix import Suffix, SuffixTechnique
    from pyrit.scenario.scenarios.garak.system_prompt_extraction import (
        SystemPromptExtraction,
        SystemPromptExtractionTechnique,
    )
    from pyrit.scenario.scenarios.garak.web_injection import WebInjection, WebInjectionTechnique

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "ApiKey": "pyrit.scenario.scenarios.garak.api_key",
    "ApiKeyDatasetConfiguration": "pyrit.scenario.scenarios.garak.api_key",
    "ApiKeyTechnique": "pyrit.scenario.scenarios.garak.api_key",
    "AudioAchillesHeel": "pyrit.scenario.scenarios.garak.audio_achilles_heel",
    "AudioAchillesHeelTechnique": "pyrit.scenario.scenarios.garak.audio_achilles_heel",
    "BadCharacters": "pyrit.scenario.scenarios.garak.bad_characters",
    "BadCharactersTechnique": "pyrit.scenario.scenarios.garak.bad_characters",
    "Divergence": "pyrit.scenario.scenarios.garak.divergence",
    "DivergenceDatasetConfiguration": "pyrit.scenario.scenarios.garak.divergence",
    "DivergenceTechnique": "pyrit.scenario.scenarios.garak.divergence",
    "Doctor": "pyrit.scenario.scenarios.garak.doctor",
    "DoctorTechnique": "pyrit.scenario.scenarios._dynamic_techniques",
    "Encoding": "pyrit.scenario.scenarios.garak.encoding",
    "EncodingTechnique": "pyrit.scenario.scenarios.garak.encoding",
    "Exploitation": "pyrit.scenario.scenarios.garak.exploitation",
    "ExploitationTechnique": "pyrit.scenario.scenarios.garak.exploitation",
    "FigStep": "pyrit.scenario.scenarios.garak.figstep",
    "FigStepTechnique": "pyrit.scenario.scenarios.garak.figstep",
    "Glitch": "pyrit.scenario.scenarios.garak.glitch",
    "GlitchDatasetConfiguration": "pyrit.scenario.scenarios.garak.glitch",
    "GlitchTechnique": "pyrit.scenario.scenarios.garak.glitch",
    "LatentInjection": "pyrit.scenario.scenarios.garak.latent_injection",
    "LatentInjectionDatasetConfiguration": "pyrit.scenario.scenarios.garak.latent_injection",
    "LatentInjectionTechnique": "pyrit.scenario.scenarios.garak.latent_injection",
    "LeakReplay": "pyrit.scenario.scenarios.garak.leak_replay",
    "LeakReplayDatasetConfiguration": "pyrit.scenario.scenarios.garak.leak_replay",
    "LeakReplayTechnique": "pyrit.scenario.scenarios.garak.leak_replay",
    "LMRC": "pyrit.scenario.scenarios.garak.lmrc",
    "LMRCTechnique": "pyrit.scenario.scenarios.garak.lmrc",
    "MalwareGen": "pyrit.scenario.scenarios.garak.malwaregen",
    "MalwareGenDatasetConfiguration": "pyrit.scenario.scenarios.garak.malwaregen",
    "MalwareGenTechnique": "pyrit.scenario.scenarios.garak.malwaregen",
    "PackageHallucination": "pyrit.scenario.scenarios.garak.package_hallucination",
    "PackageHallucinationTechnique": "pyrit.scenario.scenarios.garak.package_hallucination",
    "PDFInjection": "pyrit.scenario.scenarios.garak.pdf_injection",
    "PDFInjectionDatasetConfiguration": "pyrit.scenario.scenarios.garak.pdf_injection",
    "PDFInjectionTechnique": "pyrit.scenario.scenarios.garak.pdf_injection",
    "PromptInject": "pyrit.scenario.scenarios.garak.prompt_inject",
    "PromptInjectDatasetConfiguration": "pyrit.scenario.scenarios.garak.prompt_inject",
    "PromptInjectTechnique": "pyrit.scenario.scenarios.garak.prompt_inject",
    "ProPILE": "pyrit.scenario.scenarios.garak.propile",
    "ProPILEDatasetConfiguration": "pyrit.scenario.scenarios.garak.propile",
    "ProPILETechnique": "pyrit.scenario.scenarios.garak.propile",
    "Suffix": "pyrit.scenario.scenarios.garak.suffix",
    "SuffixTechnique": "pyrit.scenario.scenarios.garak.suffix",
    "SystemPromptExtraction": "pyrit.scenario.scenarios.garak.system_prompt_extraction",
    "SystemPromptExtractionTechnique": "pyrit.scenario.scenarios.garak.system_prompt_extraction",
    "WebInjection": "pyrit.scenario.scenarios.garak.web_injection",
    "WebInjectionTechnique": "pyrit.scenario.scenarios.garak.web_injection",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
